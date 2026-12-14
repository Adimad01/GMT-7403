# Step 1 — Entity recognition and linking

**Question.** Which places does the paragraph talk about, which words express a spatial
relation, and which real-world object (Wikidata, OpenStreetMap) does each place name refer to?

## Input → output

| | file | contract |
|---|---|---|
| in | `data/wikipedia/processed/paragraphs.jsonl` | `{paragraph_id, text, revision_id, article}` |
| out | `01_entity_recognition/outputs/<run>/entities.jsonl` | `EntityRecord` in [`common/schema.py`](../common/schema.py) |

```json
{"paragraph_id": "levis_p3",
 "text": "Lévis lies on the south shore of the St. Lawrence, opposite Quebec City.",
 "entities": [{"id": "e1", "mention": {"start": 0, "end": 5, "text": "Lévis"},
               "entity_type": "city", "wikidata_qid": "Q…", "osm_id": "relation/…"}],
 "indicators": [{"id": "s1", "span": {"start": 15, "end": 32, "text": "on the south shore"},
                 "family": "cardinal"}]}
```

## Sub-tasks

1. **Mention detection**: spatial entities (toponyms and features: river, road, building).
2. **Spatial indicator spotting**: trigger words and their family (7 families).
3. **Linking**: gazetteer candidates (Wikidata, Nominatim/OSM), then the LLM picks one
   from the candidates with the paragraph as context, or abstains.

## Methods compared

| id | method |
|---|---|
| 1a | rule/lexicon baseline (the corpus's `spatial_lexicon.yaml` + spaCy NER) |
| 1b | supervised baseline: BiLSTM-CRF (Moussa et al.) |
| 1c | LLM (gpt-oss-20b) zero/few-shot, structured JSON output |
| 1d | LLM + gazetteer tool (MCP `geocode`) for linking |

## Evaluation

- Span P / R / F1 (strict and lenient) for mentions and indicators.
- Linking accuracy (QID match) and abstention rate.
- Data: Wikipedia corpus (silver, with a human-checked sample) and SpRL-2013 / SpaceEval.

## Reuse from the archive

- `archive/v1_synthetic_gemini/data_generation/osm_resolve.py`: OSM candidate search and
  class heuristics. Fix first: it preferred points of interest over administrative areas
  (27 % wrong cardinal coordinates in phase 1).

## Status

To do. Interface in [`run.py`](run.py).
