# Manual audit of accepted relations

Sample: 105 accepted relations (up to 15 per category, random seed 2027, `scripts/09_audit_sample.py --seed 2027`).
Judged by the assistant that built the pipeline (Claude), reading the sentence: **not** an independent human annotation;
it estimates precision of the silver annotation and lists error types. Verdicts: correct = triple, predicate and
category are right; partial = right category/trigger but an argument is imprecise (e.g. a part of the entity, a
neighbouring entity of a list); wrong = wrong argument or not a spatial relation.

| category | n | correct | partial | wrong | precision (strict) | precision (lenient: correct+partial) |
|---|---|---|---|---|---|---|
| topological | 15 | 13 | 0 | 2 | 87% | 87% |
| metric | 15 | 8 | 4 | 3 | 53% | 80% |
| cardinal | 15 | 10 | 4 | 1 | 67% | 93% |
| relative_directional | 15 | 11 | 2 | 2 | 73% | 87% |
| approximate | 15 | 6 | 7 | 2 | 40% | 87% |
| directional_motion | 15 | 8 | 4 | 3 | 53% | 80% |
| relative | 15 | 11 | 3 | 1 | 73% | 93% |
| **all** | 105 | 67 | 24 | 14 | 64% | 87% |

After the audit, two last fixes were applied (Wikidata classes are not places; a trigger inside a parenthesis needs a head mention). Status of the audited relations in the final dataset: {'same': 99, 'removed': 6}. Removed or changed items are listed below.

## Round 1 (before the audit-driven fixes, seed 2026)

| category | n | correct | partial | wrong |
|---|---|---|---|---|
| topological | 15 | 11 | 4 | 0 |
| metric | 15 | 10 | 2 | 3 |
| cardinal | 15 | 9 | 3 | 3 |
| relative_directional | 15 | 7 | 1 | 7 |
| approximate | 15 | 9 | 5 | 1 |
| directional_motion | 15 | 10 | 2 | 3 |
| relative | 15 | 11 | 4 | 0 |
| **all** | 105 | 67 | 21 | 17 |

Round-1 errors led to the fixes listed in `reports/pilot_iterations.md` (section 'Audit-driven fixes').


## Error types (round 2, partial + wrong)

- wrong_subject_np: 18
- partial_entity: 5
- wrong_subject_relative_clause: 4
- generic_concept_subject: 3
- object_truncated: 2
- wrong_coreference: 2
- wrong_predicate: 2
- wrong_subject_parenthesis: 1
- wrong_subject_list: 1

## Non-correct items

- `enwiki-459328-r1378140590-p008_r02` (topological, wrong, object_truncated): It | contains | northern — object is the adjective 'northern' (northern India) [final dataset: same]
- `enwiki-6310196-r1378558585-p027_r04` (topological, wrong, wrong_subject_relative_clause): US 1 | contains | Matanzas State Forest — the undeveloped area includes the forest [final dataset: same]
- `enwiki-25248063-r1383287810-p000_r01` (metric, partial, wrong_subject_np): Diana Fort | distance | Kladovo — the hamlet of Karatas is 8 km from Kladovo [final dataset: same]
- `enwiki-57833584-r1370480220-p004_r00` (metric, wrong, wrong_subject_relative_clause): Kinnaur | elevation | elevation of 3,350 m — Spiti Valley is at 3,350 m [final dataset: same]
- `enwiki-71198314-r1253788452-p000_r03` (metric, partial, wrong_subject_np): it | elevation | 1,864 m (6,115 ft) above sea level — the pass is at 1,864 m [final dataset: same]
- `enwiki-4239712-r1374358185-p000_r00` (metric, partial, generic_concept_subject): reservoir | distance | Elk City, Kansas — subject is the concept 'reservoir', not Elk City Reservoir [final dataset: removed]
- `enwiki-21329623-r1372198641-p000_r03` (metric, wrong, wrong_coreference): The highest summit | distance | Telkwa — 'The highest summit' is Howson Peak, not the range [final dataset: same]
- `enwiki-84195-r1383464291-p000_r00` (metric, wrong, wrong_predicate): It | width | 360 miles (580 km) across — 'runs for 360 miles across' is a length [final dataset: same]
- `enwiki-29173737-r1369142195-p000_r04` (metric, partial, partial_entity): It | elevation | elevation of 1,127 m — its highest peak has the elevation [final dataset: same]
- `enwiki-5381823-r1367663535-p002_r03` (cardinal, partial, wrong_subject_np): The brook | in_northeast_part_of | Cornish Flat — the dam is at the NE edge of Cornish Flat [final dataset: same]
- `enwiki-23577193-r1367399873-p001_r02` (cardinal, partial, partial_entity): river | east_of | Deepwater — the source is east of Deepwater [final dataset: removed]
- `enwiki-53214-r1377026912-p105_r12` (cardinal, partial, wrong_subject_np): A678 | north_of | Accrington — the company site is north of Accrington [final dataset: same]
- `enwiki-21329623-r1372198641-p000_r04` (cardinal, wrong, wrong_coreference): The highest summit | southwest_of | Telkwa — 'The highest summit' is Howson Peak [final dataset: same]
- `enwiki-15719222-r1367779346-p000_r03` (cardinal, partial, partial_entity): Irish Sea | north_of | Tywyn — the mouth / part of the Irish Sea is north of Tywyn [final dataset: same]
- `enwiki-2392773-r1381788204-p002_r01` (relative_directional, partial, wrong_subject_np): Forth and Cart Canal | opposite | River Cart — junction with the Clyde is opposite the Cart [final dataset: same]
- `enwiki-40217170-r1372631006-p000_r03` (relative_directional, wrong, wrong_subject_np): Yangtze | opposite | Wulian Feng — the Daliang (not the Yangtze) is opposite the Wulian Feng [final dataset: same]
- `enwiki-1372342-r1374349795-p000_r00` (relative_directional, wrong, generic_concept_subject): Elizabethan baroque | right_of | Dnipro River — subject is an architectural style [final dataset: removed]
- `enwiki-43646384-r1338966990-p001_r01` (relative_directional, partial, wrong_subject_np): I-5 road | left_of | Yantra — the junction is on the left bank [final dataset: same]
- `enwiki-5298908-r1266612263-p010_r02` (approximate, partial, wrong_subject_np): The road | near | Novoselitsy — the Msta crossing is near Novoselitsy [final dataset: removed]
- `enwiki-843544-r1368791881-p002_r00` (approximate, wrong, wrong_subject_parenthesis): Black Combe | on_outskirts_of | Whitehaven — Scilly Banks (not a mention) is on the outskirts [final dataset: removed]
- `enwiki-8856744-r1326016473-p000_r04` (approximate, partial, generic_concept_subject): motorway | near | Chamonix — subject is the concept 'motorway' (A40) [final dataset: removed]
- `enwiki-16099444-r1368619614-p002_r06` (approximate, partial, wrong_subject_np): the mountain | near | Mount Frissell — hiking route context [final dataset: same]
- `enwiki-426476-r1374553914-p015_r02` (approximate, partial, wrong_subject_np): the district | near | Wildsworth — the boundary meeting point is close to Wildsworth [final dataset: same]
- `enwiki-240912-r1378000679-p000_r06` (approximate, partial, partial_entity): The castle | near | Lech — close to the mouth of the Lech [final dataset: same]
- `enwiki-23577462-r1367614185-p001_r00` (approximate, partial, wrong_subject_np): Edward River | near | Moonahcullah — the departure point is near Moonahcullah [final dataset: same]
- `enwiki-1416189-r1370752084-p003_r02` (approximate, wrong, wrong_subject_np): New York National Guard | around | Anthony's Nose — the highway goes around Anthony's Nose [final dataset: same]
- `enwiki-5380865-r1367800083-p002_r04` (approximate, partial, wrong_subject_np): New Hampshire Route 25 | near | Connecticut River — the endpoint (NH 10) is near the river [final dataset: same]
- `enwiki-162234-r1376793005-p026_r04` (directional_motion, partial, wrong_subject_np): B 247 | along | Lichtenau — a section of the route runs along the Lichtenau [final dataset: same]
- `enwiki-6310196-r1378558585-p015_r02` (directional_motion, wrong, wrong_subject_relative_clause): SR 704 | through | West Palm Beach — US 1 runs through West Palm Beach [final dataset: same]
- `enwiki-11767097-r1373654964-p000_r02` (directional_motion, wrong, wrong_subject_np): Niagara River | along | Lake Ontario — the shoreline is along Lake Ontario [final dataset: same]
- `enwiki-16971399-r1376966843-p002_r03` (directional_motion, partial, wrong_predicate): Brașov | via | DN1 — Brasov is reached via DN1 [final dataset: same]
- `enwiki-74209-r1376869429-p000_r04` (directional_motion, wrong, wrong_subject_list): Philippine Sea | via | Sulu Sea — list structure 'X via Y, Z via W' [final dataset: same]
- `enwiki-459328-r1378140590-p016_r01` (directional_motion, partial, partial_entity): Ganges | across | Uttar Pradesh — the Ganges Plain extends across the states [final dataset: same]
- `enwiki-1166131-r1382109418-p000_r02` (directional_motion, partial, object_truncated): Tapti River | into | Arabian — object 'Arabian' for Arabian Sea [final dataset: same]
- `enwiki-6429484-r1380754247-p011_r06` (relative, partial, wrong_subject_np): It | next_to | Walton Colliery — the services are next to the colliery [final dataset: same]
- `enwiki-4279678-r1362779355-p000_r01` (relative, wrong, wrong_subject_np): Tofino, British Columbia | adjacent_to | Pacific Rim National Park Reserve — the park, not Tofino, is adjacent to the national park reserve [final dataset: same]
- `enwiki-24780318-r1376346906-p000_r02` (relative, partial, wrong_subject_relative_clause): The town | surrounded_by | Orpinell — the valley is surrounded [final dataset: same]
- `enwiki-23518597-r1367843543-p000_r03` (relative, partial, wrong_subject_np): Warunta River | next_to | Caribbean Sea — the lagoon is beside the Caribbean Sea [final dataset: same]
