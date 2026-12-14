# From text to spatial graph: spatial extraction and reasoning with LLMs

PhD project, Université Laval (sciences géomatiques).
Imad Eddine Lassakeur — supervision Thierry Badard, co-supervision Luc Lamontagne.

**Goal.** Make large language models *geo-aware*: read a text, build a spatial graph of the
places and relations it describes, reason over that graph, and justify each answer, using
geospatial tools (MCP) whenever the model needs them.

## The pipeline

```mermaid
flowchart LR
    T[Wikipedia paragraph] --> S1[1. Entity recognition<br/>and linking]
    S1 --> S2[2. Text to predicate<br/>to triplet]
    S2 --> S3[3. Triplets to<br/>spatial graph]
    S3 --> S4[4. Reasoning<br/>on the graph]
    S4 --> S5[5. Justification<br/>and faithfulness]
    M[(MCP geospatial tools:<br/>geocode, geometry, DE-9IM,<br/>bearing, composition)] -.-> S1 & S2 & S3 & S4 & S5
```

| step | folder | question | output |
|---|---|---|---|
| 1 | [`01_entity_recognition/`](01_entity_recognition/) | Which places and spatial words are in the text, and which real objects are they? | `EntityRecord` |
| 2 | [`02_text_to_triplets/`](02_text_to_triplets/) | Which predicate holds between two places? | `TripletRecord` |
| 3 | [`03_text_to_graph/`](03_text_to_graph/) | How do triplets combine into a graph that separates text from geometry? | `SpatialGraph` |
| 4 | [`04_graph_reasoning/`](04_graph_reasoning/) | Does a graph with tools beat raw text on multi-hop questions? | `Answer` |
| 5 | [`05_justification_mcp/`](05_justification_mcp/) | Is the explanation faithful? Plus the MCP tool server. | `JustifiedAnswer` |

Each step reads the previous step's JSON Lines output and writes its own. The contracts are
in [`common/schema.py`](common/schema.py), so each step can be run, replaced and evaluated
on its own.

## Repository layout

```
01_entity_recognition/   step 1  (README, run.py, outputs/)
02_text_to_triplets/     step 2
03_text_to_graph/        step 3
04_graph_reasoning/      step 4
05_justification_mcp/    step 5 + mcp_server/
common/                  data contracts and I/O shared by all steps
data/wikipedia/          new data: real Wikipedia corpus (raw/, processed/)
tests/                   offline tests (no GPU)
archive/v1_synthetic_gemini/
                         phase 1 (GMT-7403): prompting strategies and LoRA on
                         synthetic Gemini data. Kept as preliminary results.
```

## Data

[`data/wikipedia/`](data/wikipedia/): 3,321 revision-pinned paragraphs, 8,729 spatial
triples in 7 families, entities linked to Wikidata and OpenStreetMap.

## Preliminary results (phase 1, archived)

On synthetic single-sentence data, per-family LoRA adapters on gpt-oss-20b raised accuracy
from 51–84 % to 81–99 %. Prompting strategies (CoT, ToT, GoT) made no measurable difference,
and adding OSM facts as text did not help. Details and lessons:
[`archive/v1_synthetic_gemini/RESULTS_SUMMARY.md`](archive/v1_synthetic_gemini/RESULTS_SUMMARY.md).

## Setup

```bash
git clone https://github.com/Adimad01/GMT-7403.git && cd GMT-7403
python3 -m pip install --user -r requirements.txt
python3 tests/test_schema.py
```

Runs on the ULaval JupyterHub GPU server (MIG A100). Model weights are not stored in git.

## Status (December 2026)

| step | status |
|---|---|
| 1 | interface and contract defined |
| 2 | topological dataset, splits and 20-cell experiment grid ready; running on the GPU server |
| 3 | interface defined |
| 4 | interface defined; CoT/ToT/GoT baselines available in the archive |
| 5 | interface and MCP tool list defined |
