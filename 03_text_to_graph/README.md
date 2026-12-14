# Step 3 — From triplets to a spatial graph

**Question.** How do the triplets of one or many paragraphs combine into one graph that
separates what the text says from what geometry shows, and that makes implicit relations
explicit?

## Input → output

| | file | contract |
|---|---|---|
| in | `02_text_to_triplets/outputs/<run>/triplets.jsonl` | `TripletRecord` |
| out | `03_text_to_graph/outputs/<run>/graph.jsonl` | `SpatialGraph` (one per line) |

## Construction

1. **Nodes**: linked entities, merged by Wikidata QID (unlinked mentions stay separate).
2. **Two edge layers**:
   - `expressed`: relations stated in the text (step 2);
   - `computed`: the same pair's relation computed from OSM geometry (DE-9IM, bearing, distance).
3. **Plausibility** of each expressed edge against its computed edge:
   `consistent`, `contradicted` or `not_verifiable` (no geometry, or a vague relation).
4. **Composition** (`inferred` layer): RCC-8 and cardinal composition tables, with path
   consistency to detect contradictions.
5. **One bounded revision**: a contradicted edge is sent back to step 2 once with the
   geometric evidence; the second answer is kept, with both in the provenance.

## Evaluation

- Edge precision/recall against the corpus's gold triples.
- Share of contradicted edges, and how many the revision fixes.
- Consistency of the inferred layer (no cycle of contradictory relations).

## Tools

NetworkX for the graph; Shapely for geometry; the computation functions are the same ones
exposed as MCP tools in step 5, so the graph builder and the LLM call identical code.

## Status

To do. Interface in [`run.py`](run.py).
