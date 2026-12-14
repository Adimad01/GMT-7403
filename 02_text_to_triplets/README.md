# Step 2 — From text to predicate to triplet

**Question.** For each pair of entities joined by a spatial indicator, which canonical
predicate holds, giving a triplet `(subject, predicate, object)`?

## Input → output

| | file | contract |
|---|---|---|
| in | `01_entity_recognition/outputs/<run>/entities.jsonl` | `EntityRecord` |
| out | `02_text_to_triplets/outputs/<run>/triplets.jsonl` | `TripletRecord` |

```json
{"subject": "e1", "predicate": "south_of", "object": "e2", "family": "cardinal",
 "evidence": {"start": 15, "end": 32, "text": "on the south shore"},
 "confidence": 0.93, "produced_by": "lora:cardinal"}
```

## Predicate vocabulary (7 families)

Examples; the final list follows the corpus lexicon (`config/spatial_lexicon.yaml` in the Wikipedia corpus).

| family | predicates (examples) |
|---|---|
| topological | within, contains, touches, crosses, overlaps, disjoint, equals |
| cardinal | north_of, south_of, east_of, west_of, NE/NW/SE/SW |
| metric | distance (value + unit) |
| directional_motion | flows_into, runs_from_to |
| relative | left_of, right_of, in_front_of, behind |
| approximate | near, far_from |
| relative_directional | opposite, across_from |

## Methods compared

| id | method |
|---|---|
| 2a | LLM alone (zero-shot / few-shot), one prompt per pair |
| 2b | one LoRA specialist per family on gpt-oss-20b (phase 1 showed this is the only large effect) |
| 2c | predicate computed from geometry (OSM) by a tool: not from the text, used as a reference and to flag disagreements |

## Evaluation

- Accuracy and macro-F1 per family, clustered by fact; McNemar + Holm between methods.
- Controls carried over from phase 1: bag-of-words baseline, invented place names,
  out-of-distribution places, single shared adapter vs per-family adapters.
- Data: the Wikipedia corpus's 8,729 accepted triples (silver) and a human-checked subset.

## Reuse from the archive

- `src/spatial_eval/finetune.py` (LoRA, loss on the answer only), `runner.py`, `metrics.py`.
- `scripts/lexical_baseline.py` as the control.

## Status

To do. Interface in [`run.py`](run.py).
