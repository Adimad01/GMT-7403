# Pilot run and pipeline improvements

The pilot ran on 2026-11-04:

```bash
scripts/01_explore.py --pilot
```

```bash
scripts/02_extract_paragraphs.py --pilot
```

- **Explorer:** 2 phrases × 7 topics × 1 template per category.
- **Pool:** 12 paragraphs per category, 87 in total.
- **Processing:** steps 03–07 ran end to end on this pool. The results were
  inspected by reading samples of accepted and rejected relations for each
  category.

The pilot paragraphs stay in the pool of the full run. They were re-processed
with the final rules, like every other paragraph.

## Problems found, and fixes

| # | observation in the pilot | fix |
|---|---|---|
| 1 | Wikimedia answers HTTP 429. Without contact information in the User-Agent, the 2026 limits allow 10 requests/min, shared by Wikipedia and Wikidata. | 6.2 s spacing for MediaWiki and Wikidata; `Retry-After` honoured; `http.contact_url` option documented. |
| 2 | Overpass main server "at capacity" (502), other endpoints time out. | Endpoint rotation; QLever osm2rdf fallback for the same wikidata-tag question; QLever WKT for geometries (Overpass `out geom` about 3 s per element); batches of 150 QIDs (Overpass cost is per request). |
| 3 | Languages ("Occitan", "German"), agencies (USGS), list articles and generic concept links ("sea", "tributary", "spring") typed as places. | Spatial typing rewritten: geographic class first; then non-place class keywords; items without P31 but with P279 (classes) are not places; "type of …" classes are not places; new `boundary` type. |
| 4 | Area adjectives "231-hectare (570-acre)" missed, then counted twice. | `met_area_hyphen` pattern; a metric value inside the conversion parenthesis of the previous one is dropped. |
| 5 | "260 miles (418 km) of the river" read as a distance. | A metric distance needs a direction + of/from, or from / away from / outside / off / upstream of. |
| 6 | "the 346 km-long Drina River": the length was given to the sentence subject. | A hyphenated measure after the/its attaches to the following mention, or is rejected. |
| 7 | Subject taken from an oblique ("M8 runs through the centre of **Velsk** … along the left bank"). | Mentions after a preposition (or after and/or) cannot be subjects, except "the town of X". |
| 8 | PP attached to a common noun ("the continental shelf break south of Iceland" → Denmark Strait south of Iceland). | A prepositional trigger right after a lowercase noun is rejected, unless that noun is a copular predicate ("X is a village near Y"). |
| 9 | Concessive / coordinated clauses ("located within Custer County, although … the mountain is in Boise County"). | Clause breaks at ";", ", although/though/but/while/whereas" and ", and the/it…". |
| 10 | Noun-modifier relations ("the Actual Ground Position Line between India and Pakistan" → the subject was the sentence subject). | A mention directly before a prepositional trigger is its subject ("adjacent_np"), except in "City, State" chains. |
| 11 | Parentheticals ("Shenkursk (located on the right bank of the Vaga)"). | Subject = the mention just before "(". |
| 12 | Inverted sentences ("Opposite Silver River … is Twenty-Mile Bay"). | Rule "inverted", only when the trigger opens the sentence. |
| 13 | Participial fronting too permissive (subject searched anywhere after the trigger). | Postposed subject only right after the first comma following the object. |
| 14 | Coreference missed: "The 26-square-kilometre (10 sq mi) lake", "it" after a comma or after "Further", missing head nouns ("strait", "channel", "pass", "square", …). | Coreference regex allows up to 3 modifiers; pronoun patterns extended; topic noun lists extended. |
| 15 | Repeated names unlinked ("India", "Danube"): Wikipedia links only the first occurrence. | Same-article link propagation, when the anchor text has a single target in the article (method `same_article_hyperlink`, confidence 0.85). |
| 16 | The article's other names not found ("US 71" in "U.S. Route 71"). | Self-name mentions also from the Wikidata label and aliases of the article item. |
| 17 | Demonyms read as unlinked names ("the **Brazilian** state of Minas Gerais"). | Demonym allowed in the object gap; a single-word demonym is never an unlinked name. |

## Pilot numbers (before / after the fixes, same 87 paragraphs)

| stage | accepted relations | final paragraphs |
|---|---|---|
| first run | 258 | 59 |
| after the subject rules (fixes 7–13) | 165 | 48 |
| after link propagation (fix 15) | 173 | 48 |

The drop in accepted relations is intended. Most of the removed relations had a
wrong subject. The strict rules trade recall for precision: a relation is lost
rather than attached to the wrong entity.

Informative geometric agreement on the pilot:

- cardinal bearing within ±67.5°: 23/24;
- subject point inside the "within" object polygon: 5/5;
- stated distance within a factor of 2 of the point-to-point distance: 7/9.

## Full run, then audit-driven fixes (round 1 → round 2)

**Full run.** The first full run (pool of 240 per category) gave 811 final
paragraphs. Three categories were below 100:

- relative_directional 88;
- approximate 86;
- directional_motion 94.

Most of their rejections were correct: a PP attached to a common noun ("its
source near …"), or a subject that is not an entity mention. The rules were
therefore **not** loosened. Instead, the pools of these categories were enlarged
from the existing candidates: 330 for relative_directional, approximate and
directional_motion, 290 for relative, then 380 for relative_directional.

**Audit round 1** (105 accepted relations, seed 2026): 67 correct, 21 partial,
17 wrong. Fixes for the error classes it found:

| error class (round 1) | fix |
|---|---|
| "behind" used for a ranking ("second tallest building … behind Suzhou IFS") | `exclude_context` on `rd_behind` (ranking words before the trigger) |
| "12,6 km" read as 6 km | decimal comma supported; no number match inside a longer number |
| measure of another noun ("a 3.2 km long airstrip", "a 6 km lake covering 240 acres") | adjectival measures and measure participles are rejected unless predicated of the subject by a copula |
| PP modifying the previous named NP ("at the A4 road opposite …", "the village of Taipak on the right bank …") | the adjacent-NP rule is checked before the oblique filter; never when that NP is a container or endpoint ("in eastern Serbia on the outskirts of …", "from Manhattan via …") |
| list items taken as subjects ("Rajasthan in the west, Punjab, …") | list continuations are not subjects; "B in the north" → `in_north_part_of` (reversed) |
| subordinate clauses ("… as it passes through East Brookfield") | clause breaks at as / when / where / after / before / until / since + pronoun or determiner, except "known as", "such as", "as well as" |
| motion PPs in parentheses ("(via the Bush River …)") | motion triggers inside a parenthesis are rejected |
| object that only modifies a common noun ("behind the East Kent coast", "the India-Pakistan border") | rejected when the mention is followed by a geographic head noun |
| self-name inside a longer name ("Red Lake" in "Lower Red Lake") | self-name skipped after a capitalised word other than a determiner or preposition |

**Audit round 2** (105 new accepted relations, seed 2027, final data): 67
correct, 24 partial, 14 wrong. Two cheap error classes were then fixed:

- Wikidata classes (items with P279 and no P625: "reservoir", "motorway",
  "Elizabethan Baroque") are not places;
- a trigger inside a parenthesis needs a head mention before the "(".

This removed 6 of the audited relations, all of them partial or wrong. On the
99 remaining audited relations: 67 correct, 20 partial, 12 wrong, i.e. 68%
strict and 88% lenient precision.
