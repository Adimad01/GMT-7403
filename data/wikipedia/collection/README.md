# Wikipedia spatial-relation corpus (dataset preparation, PhD thesis "Du texte au graphe spatial")

This pipeline:

- collects **complete, unedited English Wikipedia paragraphs** that describe
  spatial relations;
- extracts their **spatial entities** and **relations as triples** (A, relation,
  B), each with the exact supporting text span;
- links every entity to **Wikidata** and **OpenStreetMap**, with an explicit
  method, confidence and status.

The corpus feeds:

- step 1 of the thesis: entities, relation passages and their type;
- step 3 of the thesis: the extracted graph compared with a reference graph.

Provenance, traceability and reproducibility come first. Every record can be
traced back to an article revision, a paragraph index and character offsets.
Every link records how it was obtained.

> The extraction is **rule-based and deterministic**: lexicon and argument
> attachment rules (`config/`, `src/spatialcorpus/relations.py`). It is a
> *silver* annotation with measured weaknesses (`reports/`), not a gold
> standard. A human review is needed before any use as evaluation ground truth.

## Layout

```
config/
  collection_config.yaml   all parameters (rate limits, targets, topics, search phrases)
  spatial_lexicon.yaml     trigger patterns (one category per pattern)
  category_criteria.md     written classification criteria and argument rules
scripts/                   entry points, run in order
  01_explore.py            MediaWiki search -> candidate articles per category
  02_extract_paragraphs.py parse API -> paragraphs (revision pinned) -> pool
  03_extract_entities.py   mentions (links, self-name, coreference), triggers, link titles -> QIDs
  04_enrich_wikidata.py    Wikidata records (labels, aliases, P31, P131..., P625, OSM ids, measures) + spatial typing
  05_enrich_osm.py         Overpass (wikidata tag, then P402/P10689/P11693), Nominatim fallback, geometries
  06_resolve_entities.py   relation assembly, canonical entities, link statuses, OSM coherence
  07_validate.py           validation checks, de-duplication, final datasets
  08_report.py             reports
  09_audit_sample.py       draws the manual-audit sample (verdicts in reports/manual_audit.jsonl)
  run_collection.sh        steps 1-2;  run_processing.sh  steps 3-8
src/spatialcorpus/         modules (http, mediawiki, paragraphs, lexicon, mentions,
                           relations, wikidata, osm, geo, validation, common)
data/raw/<category>/       candidates.jsonl, queries_done.jsonl, processed_titles.jsonl, paragraphs.jsonl
data/raw/articles.jsonl    article metadata (title, pageid, revid, QID, lead subject noun)
data/raw/_cache/           gzip cache of API responses (resumability; can be deleted)
data/processed/            intermediate files (annotations, Wikidata, OSM lookups, candidates, validated relations)
data/final/                final datasets (see below)
reports/                   collection_summary.md, category_statistics.csv, data_quality_report.md, audit
logs/                      run logs, api_retries.jsonl, api_failures.jsonl, linking_issues.jsonl
```

## Reproducing the collection

Requirements: Python 3.14 (3.11+ works) and network access.

```bash
uv venv .venv --python 3.14
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

**A. Re-run the whole collection.** New searches return the current Wikipedia,
so the texts may differ from this version.

```bash
scripts/run_collection.sh
```

```bash
scripts/run_processing.sh
```

Every step is **resumable**:

- queries, processed titles, Wikidata and OSM lookups already done are skipped;
- API responses are cached in `data/raw/_cache/`;
- re-running a script continues where it stopped.

The scripts must run in order (01 → 08). `--pilot` on 01/02 runs the small
per-category test sample.

**B. Reproduce exactly this version's texts.** This uses the pinned revision of
every paragraph:

```bash
.venv/bin/python scripts/02_extract_paragraphs.py --from-manifest data/final/source_manifest.csv
```

```bash
scripts/run_processing.sh
```

How it works:

- `--from-manifest` fetches each paragraph with `action=parse&oldid=<revid>` and
  re-selects the same paragraph index;
- if the parser output of an old revision changed, the stored `text_sha1` will
  differ, and the script logs a warning.

Wikidata and OSM are live databases, so steps 04–05 reflect their state on the
day of the run. The run date is in the logs and in `retrieved_at`.

### Rate limits and politeness

- **MediaWiki and Wikidata Action APIs:**
  - serial requests;
  - the `maxlag=5` parameter;
  - a generic descriptive User-Agent with no personal e-mail;
  - backoff on 429/5xx that honours `Retry-After`.

  Since the 2026 Wikimedia rate limits, a User-Agent **without contact
  information** counts as "unidentified" and is limited to **10 requests/min**,
  shared by Wikipedia and Wikidata. The config therefore spaces requests by
  6.2 s, and a full run takes several hours. To speed it up:
  - set `http.contact_url` to a project URL (no e-mail needed), which raises the
    limit to 200/min;
  - lower `mediawiki.min_interval_s` and `wikidata.min_interval_s` to about
    0.4 s.
- **Overpass:** at least 2 s between queries; batches of 150 QIDs; endpoint
  rotation (overpass-api.de, private.coffee, mail.ru); retries with backoff;
  everything cached.

  If every endpoint fails for a batch, the same wikidata-tag question is asked
  to **QLever** (osm2rdf SPARQL, `osm.qlever_endpoint`), with method
  `qlever_osm_wikidata_tag`. This was not needed in this run: all lookups came
  from Overpass.

  Geometries are fetched as WKT from QLever (the same OSM element ids), with
  Overpass `out geom` as fallback, because Overpass needed about 3 s per element
  under load. The QLever planet snapshot can be a few days older than the live
  database.
- **Nominatim:** at most 1 request/s; only for relation arguments without any
  OSM match; cached.

## What is collected

**Paragraphs** (`data/final/paragraphs.jsonl`, `.csv`):
- `paragraph_id`, a stable id: `enwiki-<pageid>-r<revid>-p<index>`;
- article title, `url`, `revision_url` (oldid permalink), `revid`, `pageid`,
  `article_qid`;
- `section` and `section_path` (heading hierarchy), `paragraph_index` (0-based,
  among non-empty `<p>` of the article body);
- `text`, the rendered text of the paragraph;
- `html`, the original paragraph HTML, kept for provenance;
- `primary_category`, `categories_present`, `topic`, `collection_query`,
  `retrieved_at`, `license`.

`text` is the rendered paragraph minus reference markers `[1]`, edit links and
the coordinates widget. Paragraphs are never shortened, paraphrased or
generated.

**Mentions** (`data/final/mentions.*`):
- surface form, character offsets (`text[start:end] == surface`), normalized
  name (the Wikidata label), coarse type;
- role: `subject`, `reference` or `object`, as defined in
  `config/category_criteria.md`;
- kind: `link`, `red_link`, `link_no_qid`, `self_name`, `coreference`,
  `pronoun` or `unlinked`;
- `wikidata_link`: method, confidence, status.

**Relations** (`data/final/relations.*`):
- the triple (subject, predicate, object [, object2]), or a quantity literal for
  metric attributes;
- the category and canonical predicate;
- `trigger`, `evidence` (exact span with offsets) and `sentence`;
- `pattern_id`, the subject-attachment rule used (`subject_source`), `support`
  (`explicit` or `coreference`) and `warnings`;
- `geometric_agreement` and `wikidata_measure_agreement`. These are informative
  only: the text is the reference.

**Entities** (`data/final/entities.*`), one per QID; unresolved names are kept
per paragraph and never merged by name:
- Wikidata: QID, label, aliases, description, P31 (with labels), P131, P17,
  P706, P361, P206, P4552, P30, P625, P402 / P10689 / P11693, P2043 / P2046 /
  P2044 / P2048 / P2049, URL;
- OSM: element type and id, URL, name(s), tags, coarse OSM type,
  `geometry_kind`, method, confidence, status;
- coherence: whether the OSM type is compatible with the Wikidata type, and the
  distance from Wikidata P625 to the OSM geometry.

The geometries are in `data/final/osm_geometries.jsonl` (GeoJSON, WGS84).

`data/final/by_category/<category>.jsonl` holds self-contained records:
paragraph + entities + relations, for paragraphs whose primary category is
`<category>`.

## Linking policy

**Wikidata.** The QID comes only from the paragraph's **own hyperlinks**
(`pageprops.wikibase_item`, redirects followed), or from the article itself for
its self-name and coreferences. There is **no name-only matching**. Statuses:

| status | when |
|---|---|
| `verified` | direct link, link through a redirect, self-name, definite-NP coreference |
| `ambiguous` | link to a disambiguation page, redirect to a section, sentence-initial pronoun "It" |
| `unresolved` | red link, linked page without a Wikidata item, or a capitalised name without a link |

**OSM.** Methods are tried in order:
1. Overpass `wikidata=<QID>`;
2. Overpass by the ids that Wikidata gives in P402 / P10689 / P11693;
3. Nominatim, by label, only for relation arguments.

A Nominatim result is accepted in two cases only:
- it carries `wikidata=<QID>`; status `verified`;
- it is within 5 km of P625, has the same name and a compatible type; status
  `ambiguous` (a candidate to review).

An element found by Wikidata becomes `ambiguous` instead of `verified` when its
OSM type is incompatible with the Wikidata type, or when its geometry lies more
than 25 km from P625. When several elements carry the same tag, the choice is
deterministic: type-compatible first, then relation > way > node, then the
largest bounding box. The others are listed in `other_candidates`. Every failure
and ambiguity is logged in `logs/linking_issues.jsonl`.

## Validation

`scripts/07_validate.py` checks every relation; the full list and the counts
are in `reports/data_quality_report.md`. Checks:

- **category:** the pattern belongs to the category; arguments are places; a
  metric relation has a number and a unit;
- **explicit support:** subject and object are in the trigger's sentence;
  implicit subjects are rejected; the evidence is an exact slice of the text;
- **entities in text:** the offsets reproduce the surface form;
- **identity:** the subject is not the object;
- **link coherence:** Wikidata and OSM status, type compatibility, distance;
- **duplicates:** exact and near-duplicate paragraphs, duplicate triples.

A paragraph is final if it has at least one accepted relation of its primary
category. There is no train/test split.

## Results of this version (run of 2026-11-04/05)

| category | final paragraphs | accepted relations of the category* | audit: correct / partial / wrong (n=15) |
|---|---|---|---|
| topological | 128 | 510 | 13 / 0 / 2 |
| metric | 148 | 466 | 8 / 4 / 3 |
| cardinal | 144 | 511 | 10 / 4 / 1 |
| relative_directional | 114 | 136 | 11 / 2 / 2 |
| approximate | 109 | 193 | 6 / 7 / 2 |
| directional_motion | 118 | 353 | 8 / 4 / 3 |
| relative | 115 | 184 | 11 / 3 / 1 |
| **total** | **876** (774 articles) | **2,353** | **67 / 24 / 14** |

\* Counted over all final paragraphs. A paragraph can contain relations of
several categories.

- **Entities:** 5,326 unique entities (5,045 QIDs, 281 unresolved names).
- **Wikidata status of argument mentions:** 2,865 verified, 382 ambiguous, 291
  unresolved.
- **OSM status of spatial QIDs:**
  - 3,845 verified (76%);
  - 392 ambiguous (230 name+coordinate candidates from Nominatim, the rest with
    incoherent type or distance);
  - 808 unresolved.

Details are in `reports/collection_summary.md`,
`reports/category_statistics.csv`, `reports/data_quality_report.md`,
`reports/manual_audit.md` and `reports/pilot_iterations.md`.

## Known limitations

See `reports/data_quality_report.md` and `reports/manual_audit.md`.

- **Precision of the silver triples.** In a manual audit of 105 accepted
  relations (`reports/manual_audit.md`), 64% are fully correct and 87% are
  correct or partially correct. Accuracy is highest for topological, relative
  and relative-directional relations, and lowest for approximate (many partial
  cases) and for metric and motion relations. The audit was done by the
  assistant that built the pipeline, not by an independent annotator; a human
  review is the next step.
- **Lead bias.** 78% of the paragraphs are article leads. Lead paragraphs carry
  most of the locative statements, and the selection favours paragraphs with
  several triggers and links.
- **Recall is deliberately low.** About one candidate relation in three is
  accepted; the others lack an explicit entity argument. Relations are lost
  rather than misattached.
- Argument attachment is heuristic. Typical errors:
  - a PP attached to the wrong noun ("flows into the Fraser near Chehalis");
  - subjects that are not links (the relation is then lost, not invented);
  - lists of three or more places in complex sentences.
- Coreference covers only the article subject: definite NPs whose head noun is
  the lead's head noun, and a sentence-initial "It".
- Spatial typing of Wikidata items uses keywords on class labels (two levels of
  P279). It can miss rare classes, which are then typed `unknown` or
  `other_geo`.
- OSM geometries of large relations (more than 1 deg² bbox, such as countries or
  long rivers) are stored as their bounding box only.
- The corpus is English Wikipedia only, and topics depend on the infobox
  templates used for search.

## Live dashboard

```bash
.venv/bin/python dashboard/server.py
```

The dashboard runs at http://localhost:8765 and uses the standard library only.
The server re-reads `data/final/`, `data/raw/` and `logs/` whenever a file
changes, and the page polls it every 15 s. While the pipeline runs (for example
`scripts/run_balance.sh`), the dashboard shows:

- the running step;
- the raw pool, which grows immediately;
- every rewrite of the final datasets by `07_validate.py`. New values show a
  +/- delta against the previous version.

Its panels are:

- **Indicators:** paragraphs, relations, entities, Wikidata and OSM link rates,
  and predicate-balance coverage.
- **Paragraphs per category:** against the target of 100 per category.
- **Pipeline:** raw pool size and the last log lines.
- **Predicate balance:** each predicate against its target, with a table view.
- **Linking status:** Wikidata and OSM link status by category.
- **Topics:** a category × topic table.
- **Quality signals:** geometric agreement and the manual audit.
- **Paragraph explorer:** subjects and objects highlighted in the text, the
  relations shown as chips, and links to the article revision.
