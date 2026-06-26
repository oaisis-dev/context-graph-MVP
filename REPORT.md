# Context Graph & Memory Systems — Research Report

## The short, plain version (read this first)

**What a "context graph" is.** Most AI memory today is a big **pile of text snippets** — ask
a question, it grabs the snippets that look similar and reads them back. A context graph is
different: it's a **dated map of people, companies, and how they connect** — like a
detective's corkboard with strings between photos, and a date on every string. So the agent
can remember *where* a fact came from, what's true *now vs. before*, and can *follow
connections* between facts.

**The one big finding.** All seven tools we looked at (across three tiers) end up doing the
same core move: **find the facts that match your question, then follow the connections to
pull in related ones.** (They call it "vector-seed → graph-expand.") That one move is what
beats a plain pile-of-snippets — so it's the thing to build first.

**The four things worth stealing** (this is exactly what our MVP does):

1. **Remember where every fact came from** — so you can prove and explain it.  *(Graphiti)*
2. **Don't delete old facts — mark them "outdated."**  So you can ask "true *now*?" and "true
   *back then*?" without losing history.  *(Graphiti)*
3. **Search a few ways at once, then follow the connections.**  *(all of them)*
4. **Keep a short, always-updated card per person/company.**  *(Letta; Mem0 and LangMem add
   the housekeeping that merges duplicates and forgets stale facts)*

**What we built.** A small working context graph — `context_graph_mvp.py`, ~250 lines, no
setup, no API key — that does all four. The demo: it learns Jane worked at Acme, then moved
to Globex; it answers *"where does Jane work now?"* (Globex) and *"where in February?"*
(Acme), and when you ask about Jane it pulls in *"Acme just raised money"* by following the
connection. It's a demo that those four ideas actually work together.

**Recommendation.**
- **Want it fast?** Use **Graphiti** — it gives the dated map + smart search out of the box.
- **Want our own custom setup long-term?** Build our own on **Neo4j + LlamaIndex**, but copy
  Graphiti's "mark outdated, don't delete" trick (it doesn't come for free).
- **Either way**, the four ideas above are the keepers. The MVP is the reference for them.

### The strengths to fuse, at a glance

| What to steal | From | Why it matters (plain) |
| --- | --- | --- |
| Keep the source of each fact | Graphiti | You can prove/explain any answer |
| Mark facts outdated instead of deleting | Graphiti | Ask "now" vs "back then"; never lose history |
| Search several ways, then follow connections | all of them | Beats a flat pile of snippets |
| One simple add/search interface | Mem0 | Dead-simple to use |
| A short, self-updating card per entity | Letta | Always-handy summary, no searching |
| Split facts vs. examples vs. rules; tidy up in the background | LangMem | Keeps it fast and stops memory from bloating |
| Run it all on one small store | Cognee / Neo4j | No heavy infrastructure to prototype |

---

## The detail — how each tool actually works

*(This is the "core logic" the assignment asked for. Each tool gets a plain one-liner, then
the real mechanism + a code snippet. All current as of June 2026 and fast-moving — pin a
version before copying exact code.)*

### Tier 1 — Knowledge-graph / GraphRAG (best today)

#### Graphiti (getzep/graphiti)
**In plain words:** a memory that's a dated map, where changing a fact marks the old one
"no longer true" instead of erasing it.
- **Core logic:** each input is an **episode** (`add_episode`) kept as-is for provenance; an
  LLM pulls out entities + relationships; every relationship carries **two timestamps** —
  when it became true in the world (`valid_at`/`invalid_at`) and when the system learned it.
  A contradicting fact **invalidates** the old one (no delete). Retrieval is **hybrid**
  (similarity + keyword + following the graph), fused fast with **no LLM in the loop →
  sub-second**.
- **Store:** Neo4j / FalkorDB / Neptune; the search index lives inside the same graph DB.
- **Steal / cost:** steal the *dated, mark-outdated* memory model. Cost: an LLM runs on every
  episode to extract + dedup (the main expense).
```python
await graphiti.add_episode(name="ep1", episode_body=text, source=..., reference_time=now)
results = await graphiti.search("Who is the VP of Sales at Acme?")  # facts w/ valid_at/invalid_at
```

#### Cognee (topoteretes/cognee)
**In plain words:** turns any documents into a searchable memory that's both "find similar"
and "follow connections," with no infrastructure to set up.
- **Core logic:** **ECL** = `add()` (stage raw data) → `cognify()` (LLM pipeline: chunk →
  pull entities/relations → structure → dedup) → load into a triple-store. Its best search
  type, `GRAPH_COMPLETION`, does the universal move: similarity finds entry points → follow
  the graph to build a small relevant subgraph → LLM answers from it.
- **Store:** runs **embedded by default** (SQLite + LanceDB + Kuzu) — zero external infra.
- **Steal / cost:** steal the zero-infra default + that search pattern. Cost: `cognify()` is
  LLM-heavy/slow; lots of config; API in flux.
```python
await cognee.add("..."); await cognee.cognify()
results = await cognee.search(query_text="How are X and Y connected?",
                              query_type=SearchType.GRAPH_COMPLETION)
```

#### Neo4j GraphRAG (neo4j-graphrag-python)
**In plain words:** Neo4j's official, well-supported tool that builds the graph and searches
it, all inside one Neo4j database.
- **Core logic:** a pipeline (parse → chunk → embed → optional **schema** → LLM extracts
  entities/relations → write to Neo4j) plus retriever classes. The standout retriever,
  **`VectorCypherRetriever`**, does "find similar, then walk the graph for more context."
- **Store:** everything in **one Neo4j** (graph + built-in vector + keyword search).
- **Steal / cost:** steal the one-database design + that retriever. Cost: must run Neo4j and
  set up indexes; quality depends on a good schema.
```python
SimpleKGPipeline(llm, driver, embedder, schema={...}).run_async(text=text)
GraphRAG(retriever=VectorRetriever(driver, INDEX, embedder), llm=llm).search("...", retriever_config={"top_k": 5})
```

### Tier 2 — Memory-first

#### Mem0 (mem0ai/mem0)
**In plain words:** the simplest memory — two calls, `add()` and `search()` — that pulls out
facts for you and searches them cleverly.
- **Core logic:** an LLM extracts facts on each `add`. The 2026 "V3" version mostly **adds and
  accumulates** (older versions did add/update/delete per fact — pin your version). Search is
  **multi-signal**: similarity + keyword + **matching the same entities**, combined.
- **Store:** a vector DB + a **built-in graph layer** (entities linked automatically).
- **Steal / cost:** steal the 2-call interface + multi-signal search (matching entities is
  what makes a flat store act a bit like a graph). Cost: an LLM call on every write; memory
  can grow unbounded if you don't prune.
```python
memory.add(messages, user_id="u1")
memory.search(query="...", filters={"user_id": "u1"}, top_k=3)
```

#### Letta (formerly MemGPT, letta-ai/letta)
**In plain words:** the agent keeps a few small "memory cards" in front of it and rewrites
them itself as it learns.
- **Core logic:** **memory blocks** (small labeled notes like `human`/`persona`) always sit
  in the prompt; bigger history lives in searchable storage. There's no separate extractor —
  the model **edits its own notes** with tools (`core_memory_append`/`replace`) and searches
  long-term memory when it decides to.
- **Store:** Postgres + pgvector.
- **Steal / cost:** steal the **self-updating card per entity**. Cost: heavyweight (a server
  + Postgres); only as good as the model's discipline at updating its notes.
```python
client.agents.create(model="...", memory_blocks=[{"label":"human","value":"..."}], tools=[...])
```

#### LangMem (langchain-ai/langmem)
**In plain words:** memory split into three kinds — facts, past examples, and behavior rules
— with cleanup done in the background so it stays fast.
- **Core logic:** **semantic** (facts), **episodic** (good past interactions used as
  examples), **procedural** (rules that get folded into the system prompt). Extraction runs
  either *during* the chat (immediate, slower) or *after* in the **background** (no user
  wait).
- **Store:** LangGraph's storage (in-memory or Postgres); no dedicated graph.
- **Steal / cost:** steal the fact/example/rule split + **background cleanup** (the
  merge-and-forget step a real memory needs). Cost: maturity risk (no release since Oct 2025);
  tied to LangChain.

### Tier 3 — Build your own (Neo4j + LlamaIndex Property Graph + custom pipeline)

**In plain words:** assemble it yourself from parts, so you control everything — at the cost
of building everything.
- **Core logic (5 steps):** (1) an LLM pulls typed facts out of text, guided by your schema;
  (2) write them into a graph store, merging duplicates; (3) embed the text so you can also
  search by similarity; (4) retrieve by **both** following the graph and similarity; (5)
  combine, dedup, and hand to the LLM.
- **Strength:** total control — your own categories, your own search. **Weakness:** you build
  and maintain all of it, and there's **no dated/"mark-outdated" memory** out of the box —
  you'd hand-roll the very thing Graphiti gives free.
```python
index = PropertyGraphIndex.from_documents(
    docs, embed_model=OpenAIEmbedding(...),
    kg_extractors=[SchemaLLMPathExtractor(llm=OpenAI(...))],
    property_graph_store=Neo4jPropertyGraphStore(url="bolt://localhost:7687", ...))
index.as_query_engine(include_text=True).query("What happened at Interleaf and Viaweb?")
```

---

*See `graphiti-agent-architecture.html` for a side-by-side picture of a normal RAG agent vs.
a Graphiti-backed agent, with pros and cons.*
