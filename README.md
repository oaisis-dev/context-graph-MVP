# Context Graph MVP

A minimal, **runnable** context graph that fuses the best ideas from the leading
context-graph / agent-memory tools — built as the reference for the Oaisis GTM
agent's memory layer.

**The idea in one line:** instead of a flat pile of text snippets, this is a
*dated map* of people, companies, and how they connect — so the agent knows
what's true **now** vs **back then**, can **follow connections** between facts,
and always shows **where each fact came from**.

## What's here

| File | What it is |
| --- | --- |
| `context_graph_mvp.py` | The MVP — standard-library only, no API key, fully runnable. |
| `REPORT.md` | Research report: the core logic + code of each tool across the three tiers, and the strengths fused into the MVP. |
| `graphiti-agent-architecture.html` | Diagram: a vanilla RAG agent vs. a Graphiti-backed agent, side by side, with pros/cons (open in a browser). |

## The four primitives it fuses

One best idea from each major tool:

- **Provenance + bi-temporal memory** *(Graphiti)* — keep the source of every fact;
  when a fact changes, mark the old one "outdated" instead of deleting it.
- **Simple add/search with multi-signal retrieval** *(Mem0)*.
- **A short, self-updating profile per entity** *(Letta)*.
- **Merge/forget housekeeping** *(LangMem)*.
- *(the move they all share)* **find matching facts, then follow the connections**
  ("vector-seed → graph-expand").

## Run it

```bash
python context_graph_mvp.py
```

The demo ingests a GTM scenario (a contact changes companies over time) and shows:

- `where does Jane work?` → **Globex** (current)
- `...as of February?` → **Acme** (historical — nothing is overwritten)
- `tell me about Jane` → follows the link to surface **"Acme raised a Series A"**,
  each fact tagged with its source.

No dependencies; the "vector" similarity is a lexical stand-in — swap in real
embeddings (or adopt Graphiti) for production. See `REPORT.md` for the full
tool-by-tool breakdown and recommendation.
