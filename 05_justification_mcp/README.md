# Step 5 — Justifying the reasoning, and the MCP tools

**Question.** Can the system explain its answer with the graph path and tool results it
actually used, and is that explanation faithful?

## Two parts

### 5.1 Justified answers

| | file | contract |
|---|---|---|
| in | `04_graph_reasoning/outputs/<run>/answers.jsonl` | `Answer` |
| out | `05_justification_mcp/outputs/<run>/justified.jsonl` | `JustifiedAnswer` |

- The justification cites the edges (`reasoning_path`) and tool calls (`tool_calls`).
- **Faithfulness by counterfactuals**: change or remove an edge the justification relies
  on; a faithful explanation's answer must change accordingly, and an edge it does not
  cite must not change the answer.
- Human rating of a sample (clarity, correctness).

### 5.2 MCP server (`mcp_server/`)

One MCP server exposes the geospatial tools. The LLM decides when to call them, at any
step (linking, typing, graph check, reasoning, explanation):

| tool | does | used by |
|---|---|---|
| `geocode(name, context)` | Wikidata/OSM candidates for a place name | step 1 |
| `get_geometry(osm_id)` | geometry (cached) | steps 2–3 |
| `compute_relation(a, b, family)` | DE-9IM topology, bearing → cardinal, distance | steps 2–4 |
| `compose(r1, r2, family)` | RCC-8 / cardinal composition table | steps 3–4 |
| `check_consistency(graph)` | path consistency, contradicted edges | steps 3–5 |

Every call is logged as a `ToolCall`, so an answer's provenance is complete.

## Status

To do. Tool stubs in [`mcp_server/tools.py`](mcp_server/tools.py), interface in [`run.py`](run.py).
