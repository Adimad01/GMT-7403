# Wikipedia spatial-relation corpus (new data)

Real English Wikipedia paragraphs, pinned to a revision, with entities linked to
Wikidata and OpenStreetMap. Built in November 2026; it replaces the synthetic Gemini
data of phase 1 (`archive/v1_synthetic_gemini/`).

| | count |
|---|---:|
| paragraphs | 3,321 (from 2,521 articles) |
| accepted triples | 8,729 (of 38,759 candidates) |
| entities | 15,500 (14,581 Wikidata QIDs) |
| OSM geometries | 11,942 |

Triples per family: topological 2,379 · cardinal 2,009 · metric 1,758 ·
directional_motion 1,303 · relative 560 · approximate 437 · relative_directional 283.

## Known limits

- **Silver labels.** Relations come from the text through a regex lexicon, never from
  geometry. An audit of 105 relations gave 64 % strict / 87 % lenient precision, judged
  by an LLM, not yet by a human.
- Linking: about 82 % of Wikidata links and 75 % of OSM links verified.
- Predicates are imbalanced (e.g. `within` 846 vs `equals` 36).

## Layout

```
raw/         the corpus as built (data/final of the collection project)
processed/   paragraphs.jsonl and gold files in the formats of common/schema.py
```

The collection scripts live in the separate "Data Collection for Proposal Research Thesis"
project on Imad's Mac; they are copied here when the corpus is added.

## OSM geometries (split file)

`raw/osm_geometries.jsonl` (346 MB) is over GitHub's 100 MB limit, so git stores it as
five gzipped parts in `raw/osm_geometries_parts/` (about 19 MB each, whole lines). After
a clone or pull, rebuild it once:

```bash
bash data/wikipedia/rebuild_osm_geometries.sh
```

The script joins the parts, checks the SHA-256 in `SHA256SUMS`, and writes
`raw/osm_geometries.jsonl` (ignored by git).
