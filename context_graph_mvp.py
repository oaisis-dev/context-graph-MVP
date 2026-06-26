"""Minimal context graph — fuses the best ideas from Graphiti, Mem0, Letta, LangMem.

Single file, standard library only, runs with no API key. It is a *reference
implementation* of the four primitives worth stealing (see REPORT.md):

  1. Episodes with provenance         (Graphiti) — store raw input; facts link back to it.
  2. Bi-temporal edges; invalidate    (Graphiti) — a new fact supersedes the old one by
     instead of overwrite                          setting invalid_at, never deleting history.
  3. Vector-seed -> graph-expand       (all Tier 1) — find seed facts by similarity, then
     hybrid retrieval (Mem0)                        pull in connected facts one hop out.
  4. Self-editing per-entity profile   (Letta)    — a compact "what we know about X" block.

LangMem's contribution shows up as the separation of *episodes* (episodic) from
*facts* (semantic) and the on-demand consolidation in add_fact().

The "vector" similarity here is a lexical stand-in so the file runs with zero
dependencies; swap `_similarity` / set `embed_fn` for real embeddings in prod.
Extraction defaults to a tiny heuristic; plug an LLM extractor via `extractor=`.

Run:  python context_graph_mvp.py
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _canon(name: str) -> str:
    """Canonical key for entity resolution / dedup (MERGE-on-canonical, Tier 3)."""
    return name.strip().lower()


_STOP = {"a", "an", "the", "is", "are", "was", "of", "at", "to", "in", "on", "and"}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    id: int
    text: str
    source: str
    reference_time: datetime


@dataclass
class Edge:
    """A bi-temporal fact: (subject) --predicate--> (object), valid over a window."""
    subject: str          # display name
    predicate: str
    obj: str              # display name
    valid_at: datetime    # when it became true in the world
    invalid_at: datetime | None  # when it stopped being true (None = still current)
    episode_id: int       # provenance back to the raw episode
    fact_text: str

    def valid_when(self, at: datetime | None) -> bool:
        at = at or _now()
        return self.valid_at <= at and (self.invalid_at is None or self.invalid_at > at)


@dataclass
class Node:
    name: str
    profile: dict = field(default_factory=dict)  # predicate -> current object (Letta block)


# ---------------------------------------------------------------------------
# Heuristic extractor (default; swap for an LLM extractor in prod)
# ---------------------------------------------------------------------------

_PATTERNS = [
    # "<person> is <title> at <company>" — greedy title so the LAST " at " is the company.
    (re.compile(r"^(.+?) is (?:the |a |an )?(.+) at (.+)$", re.I),
     lambda m: [(m[1], "title", m[2]), (m[1], "works_at", m[3])]),
    # "<person> is <title> of <company>" (no "at" variant, e.g. CEO of Acme).
    (re.compile(r"^(.+?) is (?:the |a |an )?(.+) of (.+)$", re.I),
     lambda m: [(m[1], "title", m[2]), (m[1], "works_at", m[3])]),
    (re.compile(r"^(.+?) (?:moved to|joined) (.+)$", re.I),
     lambda m: [(m[1], "works_at", m[2])]),
    (re.compile(r"^(.+?) works at (.+)$", re.I),
     lambda m: [(m[1], "works_at", m[2])]),
    (re.compile(r"^(.+?) raised (?:a |an )?(.+)$", re.I),
     lambda m: [(m[1], "raised", m[2])]),
]


def heuristic_extractor(text: str) -> list[tuple[str, str, str]]:
    """Tiny rule-based (subject, predicate, object) extractor for the demo.
    In production, replace with a schema-guided LLM call (see REPORT.md Tier 3)."""
    s = text.strip().rstrip(".")
    for pattern, build in _PATTERNS:
        m = pattern.match(s)
        if m:
            return [(a.strip(), p.strip(), b.strip()) for a, p, b in build(m)]
    return []


# ---------------------------------------------------------------------------
# Context graph
# ---------------------------------------------------------------------------

class ContextGraph:
    def __init__(self, extractor=heuristic_extractor, embed_fn=None):
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.episodes: list[Episode] = []
        self.extractor = extractor
        self.embed_fn = embed_fn  # optional: text -> vector; falls back to lexical

    # -- ingestion -----------------------------------------------------------

    def add_episode(self, text: str, source: str = "unknown",
                    reference_time: datetime | None = None) -> Episode:
        """Store the raw episode (provenance, Graphiti), then extract + add facts."""
        ep = Episode(len(self.episodes), text, source, reference_time or _now())
        self.episodes.append(ep)
        for subj, pred, obj in self.extractor(text):
            self.add_fact(subj, pred, obj, episode=ep, valid_at=ep.reference_time)
        return ep

    def add_fact(self, subject: str, predicate: str, obj: str,
                 episode: Episode | None = None, source: str = "manual",
                 valid_at: datetime | None = None) -> Edge:
        """Add a fact. If it conflicts with a current fact (same subject+predicate,
        different object), INVALIDATE the old one instead of deleting it (Graphiti)."""
        valid_at = valid_at or _now()
        if episode is None:
            episode = self.add_episode(f"{subject} {predicate} {obj}", source, valid_at)
        self._ensure_node(subject)
        self._ensure_node(obj)

        for e in self.edges:  # invalidate the superseded fact, keep history
            if (e.invalid_at is None and _canon(e.subject) == _canon(subject)
                    and e.predicate == predicate and _canon(e.obj) != _canon(obj)):
                e.invalid_at = valid_at

        edge = Edge(subject, predicate, obj, valid_at, None,
                    episode.id, f"{subject} {predicate} {obj}")
        self.edges.append(edge)
        self.nodes[_canon(subject)].profile[predicate] = obj  # self-edit profile (Letta)
        return edge

    def _ensure_node(self, name: str) -> Node:
        key = _canon(name)
        if key not in self.nodes:
            self.nodes[key] = Node(name)
        return self.nodes[key]

    # -- retrieval -----------------------------------------------------------

    def _similarity(self, query: str, text: str) -> float:
        """Vector stand-in: lexical cosine over token sets (swap for embeddings)."""
        if self.embed_fn:
            a, b = self.embed_fn(query), self.embed_fn(text)
            dot = sum(x * y for x, y in zip(a, b))
            na, nb = math.hypot(*a) or 1.0, math.hypot(*b) or 1.0
            return dot / (na * nb)
        qa, qb = set(_tokens(query)), set(_tokens(text))
        if not qa or not qb:
            return 0.0
        return len(qa & qb) / math.sqrt(len(qa) * len(qb))

    def search(self, query: str, k: int = 5, as_of: datetime | None = None) -> list[Edge]:
        """Hybrid retrieval: similarity + keyword + entity-overlap to SEED, then
        GRAPH-EXPAND one hop from the seeds. as_of != None => temporal query."""
        live = [e for e in self.edges if e.valid_when(as_of)]
        q_tokens = set(_tokens(query))

        scored: dict[int, float] = {}
        for i, e in enumerate(live):
            sim = self._similarity(query, e.fact_text)                 # vector (Tier 1)
            keyword = 1.0 if q_tokens & set(_tokens(e.fact_text)) else 0.0  # keyword (Mem0)
            entity = 0.0                                                # entity overlap (Mem0)
            if set(_tokens(e.subject)) & q_tokens or set(_tokens(e.obj)) & q_tokens:
                entity = 1.0
            score = sim + 0.5 * keyword + 1.0 * entity
            if score > 0:
                scored[i] = score

        # graph-expand: pull other current facts touching the seeds' entities (Tier 1).
        seeds = {_canon(live[i].subject) for i in scored} | {_canon(live[i].obj) for i in scored}
        for i, e in enumerate(live):
            if i not in scored and (_canon(e.subject) in seeds or _canon(e.obj) in seeds):
                scored[i] = 0.4  # connected context, lower weight

        ranked = sorted(scored, key=lambda i: scored[i], reverse=True)
        return [live[i] for i in ranked[:k]]

    def recall(self, query: str, as_of: datetime | None = None) -> str:
        """Assemble retrieved facts into an LLM-ready context block (Cognee shape)."""
        facts = self.search(query, as_of=as_of)
        lines = [f"Context for: {query!r}" + (f"  (as of {as_of.date()})" if as_of else "")]
        for e in facts:
            ep = self.episodes[e.episode_id]
            lines.append(f"  - {e.fact_text}   [source: {ep.source}, episode #{ep.id}]")
        return "\n".join(lines) if facts else f"No context found for {query!r}."

    def profile(self, name: str) -> dict:
        node = self.nodes.get(_canon(name))
        return dict(node.profile) if node else {}


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _demo() -> None:
    jan = datetime(2026, 1, 10, tzinfo=timezone.utc)
    june = datetime(2026, 6, 20, tzinfo=timezone.utc)
    feb = datetime(2026, 2, 1, tzinfo=timezone.utc)

    cg = ContextGraph()
    # Episodes carry provenance; the extractor turns them into facts.
    cg.add_episode("Acme raised a Series A", source="news", reference_time=jan)
    cg.add_episode("Jane Chen is VP of Sales at Acme", source="linkedin", reference_time=jan)
    # ...time passes, Jane changes companies. This INVALIDATES the old works_at, keeps history.
    cg.add_episode("Jane Chen moved to Globex", source="linkedin", reference_time=june)

    print("=== Current: where does Jane work? ===")
    for e in cg.search("where does Jane Chen work"):
        print(" ", e.fact_text, "(current)" if e.invalid_at is None else "(historical)")

    print("\n=== Temporal (as of Feb): where did Jane work then? ===")
    for e in cg.search("where does Jane Chen work", as_of=feb):
        print(" ", e.fact_text)

    print("\n=== recall() as of Feb -- provenance + graph-expand to Acme's funding ===")
    print(cg.recall("tell me about Jane Chen", as_of=feb))

    print("\n=== self-edited profile for Jane Chen (Letta block) ===")
    print(" ", cg.profile("Jane Chen"))

    # --- sanity checks (the fused behaviours actually work) ---
    current = [e.obj for e in cg.search("where does Jane Chen work") if e.predicate == "works_at"]
    assert "Globex" in current, current                          # current fact
    past = [e.obj for e in cg.search("where does Jane Chen work", as_of=feb) if e.predicate == "works_at"]
    assert "Acme" in past, past                                  # bi-temporal query
    assert cg.profile("Jane Chen")["works_at"] == "Globex"       # profile self-edited
    # graph-expand: asking about Jane *as of Feb* (when she was at Acme) pulls in the
    # connected "Acme raised a Series A" fact one hop out.
    assert any("raised" in e.fact_text for e in cg.search("tell me about Jane Chen", as_of=feb)), "graph-expand"
    print("\nAll checks passed.")


if __name__ == "__main__":
    _demo()
