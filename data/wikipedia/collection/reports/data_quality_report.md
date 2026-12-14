# Data quality report

Generated 2026-11-05 23:19 by `scripts/08_report.py`.

## Relation validation (all candidate relations of the pooled paragraphs)

- Candidate relations: 38759; status: {'rejected': 26631, 'accepted': 12128}
- Rejection reasons (a relation can have several):

  - `support:implicit_or_missing_subject`: 25919
  - `support:missing_object`: 16195
  - `args:no_object`: 13346
  - `args:no_second_object`: 2408
  - `category:metric_without_number_and_unit`: 269
  - `semantic:same_entity_on_both_sides`: 244
  - `duplicate:paragraph`: 51
  - `args:measure_modifies_other_noun`: 39
  - `duplicate:relation`: 18
  - `category:subject_not_spatial`: 16
  - `args:modified_noun_not_found`: 14
  - `support:object_outside_sentence`: 7
  - `category:object_not_spatial`: 1

## Accepted relations in the final paragraphs

- Count: 8729; support: {'explicit': 4724, 'coreference': 4005}
- Subject attachment rule used: {'clause_first': 7639, 'relative_clause': 386, 'adjacent_np': 516, 'parenthesis_first': 19, 'inverted': 65, 'postposed': 57, 'before_parenthesis': 37, 'modified_noun': 10}
- Warnings (qualify the linking, do not reject):

  - `support:coreference_argument`: 4005
  - `link:subject_wikidata_ambiguous`: 2089
  - `link:object_wikidata_unresolved`: 853
  - `link:subject_osm_ambiguous`: 847
  - `link:object_osm_ambiguous`: 508
  - `link:object_wikidata_ambiguous`: 290
  - `link:subject_osm_distance_fail`: 169
  - `link:object_osm_distance_fail`: 165
  - `link:subject_wikidata_unresolved`: 88
  - `link:object_osm_type_mismatch`: 71
  - `link:subject_osm_type_mismatch`: 68
  - `support:subject_after_trigger`: 57
  - `link:object_osm_distance_warn`: 54
  - `link:subject_osm_distance_warn`: 50
  - `link:object2_wikidata_unresolved`: 50
  - `link:object2_osm_ambiguous`: 11
  - `link:object2_osm_distance_fail`: 5
  - `link:object2_osm_distance_warn`: 3
  - `link:object2_wikidata_ambiguous`: 1

### Geometric agreement (informative, text is the reference)

Cardinal: bearing from the object's point to the subject's point within +/-67.5 deg of the stated direction. Distance: stated distance / point-to-point distance in [0.5, 2]. Within: subject point at most 1 km from the object polygon.

- bearing_object_to_subject: agrees 1141, disagrees 211 (84.4% agreement)
- subject_point_in_object_polygon: agrees 303, disagrees 49 (86.1% agreement)
- point_distance_km: agrees 472, disagrees 70 (87.1% agreement)
- Metric attributes vs Wikidata measure (P2043/P2046/P2044/P2048/P2049, within 15%): agrees 366, differs 102

## Entity linking

- Argument mentions, Wikidata status: {'verified': 10321, 'ambiguous': 1376, 'unresolved': 937}
- Spatial QIDs: 14581; OSM status {'ambiguous': 1078, 'verified': 10874, 'unresolved': 2629}; P625-to-geometry distance status of linked ones: {'ok': 10846, 'fail': 203, 'not_checked': 781, 'warn': 122}
- OSM type incompatible with Wikidata type: 190
- Linking issues logged (`logs/linking_issues.jsonl`, unique QIDs over all runs): {'OSM match by name+coordinates only (candidate, needs review)': 1166, 'no OSM element found': 3128, 'OSM match incoherent with Wikidata': 712, 'osm element from P402 carries another wikidata tag': 39}

### Most frequent unresolved argument names (no hyperlink / red link)

- United States (9)
- India (7)
- Forth (5)
- Highway (4)
- Toki River (4)
- Scotland (3)
- ACT (3)
- East (3)
- London (3)
- Route (3)
- Ireland (3)
- Nagar (3)
- Sydney (3)
- Tarna River (3)
- Pacific Ocean (3)
- South (3)
- Nashville (3)
- Cork (3)
- Trent (2)
- West Hill (2)
- Whitemarsh (2)
- Queensland (2)
- Oberhof (2)
- Swiss (2)
- Europe (2)

### Ambiguous Wikidata links among arguments

- A638 road [pronoun_to_article_subject] (20)
- Alabama State Route 101 [pronoun_to_article_subject] (10)
- West Lindsey [pronoun_to_article_subject] (9)
- Japan National Route 19 [pronoun_to_article_subject] (8)
- Maine State Route 27 [pronoun_to_article_subject] (6)
- A6 road [pronoun_to_article_subject] (5)
- National Trails System [hyperlink_redirect_to_section] (5)
- A57 road [pronoun_to_article_subject] (5)
- N1 Western Bypass [pronoun_to_article_subject] (5)
- R55 route [pronoun_to_article_subject] (4)
- Red River [pronoun_to_article_subject] (4)
- Indo-Gangetic Plain [pronoun_to_article_subject] (3)
- Khost Province [pronoun_to_article_subject] (3)
- Egattur [pronoun_to_article_subject] (3)
- M8 Kholmogory Federal Highway [pronoun_to_article_subject] (3)
- Pennsylvania Turnpike [pronoun_to_article_subject] (3)
- Souhegan River [pronoun_to_article_subject] (3)
- Kedarnath [pronoun_to_article_subject] (3)
- Zenica-Doboj Canton [pronoun_to_article_subject] (3)
- Mediterranean Sea [pronoun_to_article_subject] (3)
- New Jersey Route 49 [pronoun_to_article_subject] (3)
- Saskatchewan Highway 8 [pronoun_to_article_subject] (3)
- New Jersey Route 27 [pronoun_to_article_subject] (3)
- Shannon Park [pronoun_to_article_subject] (3)
- Bocom Financial Towers [pronoun_to_article_subject] (3)

### OSM ambiguous (sample)

- Q5465 Cape Town (landmark): overpass_wikidata_tag node/32675806 (settlement), type_ok=False, distance=0.732 km
- Q199479 Solomon Sea (sea_water): overpass_wikidata_tag node/305640105 (sea_water), type_ok=True, distance=263.26 km
- Q98 Pacific Ocean (sea_water): overpass_wikidata_tag node/305640005 (sea_water), type_ok=True, distance=4349.001 km
- Q19871512 Bowning Creek (river): nominatim_name_coordinates way/119248382 (river), type_ok=True, distance=2.098 km
- Q12630 Gulf of Mexico (sea_water): overpass_wikidata_tag node/305639190 (sea_water), type_ok=True, distance=32.78 km
- Q5463 Rocky Mountains (mountain): overpass_wikidata_tag way/1458309038 (mountain), type_ok=True, distance=32.283 km
- Q4973638 Bromhof (settlement): nominatim_name_coordinates node/262704382 (settlement), type_ok=True, distance=0.135 km
- Q134698829 Boskruin (settlement): nominatim_name_coordinates node/38407886 (settlement), type_ok=True, distance=0.941 km
- Q33389968 Manistee National Forest (landform): overpass_wikidata_tag relation/18605885 (protected_area), type_ok=True, distance=39.956 km
- Q2962363 Durango and Silverton Narrow Gauge Railroad (admin_region): overpass_wikidata_tag relation/1835092 (road), type_ok=False, distance=0.005 km
- Q1143763 Cumbres and Toltec Scenic Railroad (admin_region): overpass_wikidata_tag relation/3814840 (road), type_ok=False, distance=0.316 km
- Q97 Atlantic Ocean (sea_water): overpass_wikidata_tag node/305640306 (sea_water), type_ok=True, distance=1760.142 km
- Q6883571 Mittry Lake (lake): nominatim_name_coordinates relation/1078958 (lake), type_ok=True, distance=0.023 km
- Q6814062 Melvin River (river): nominatim_name_coordinates way/266997558 (river), type_ok=True, distance=0.459 km
- Q2155429 River Bela (river): nominatim_name_coordinates way/1182018417 (river), type_ok=True, distance=2.911 km
- Q2155507 River Kent (protected_area): overpass_wikidata_tag relation/2890568 (river), type_ok=False, distance=0.309 km
- Q4648884 A14 road (road): overpass_wikidata_tag way/4187447 (road), type_ok=True, distance=95.239 km
- Q671343 Mont Blanc massif (mountain): overpass_wikidata_tag relation/7465762 (admin_region), type_ok=False, distance=0.0 km
- Q7337485 River Hayle (river): nominatim_name_coordinates way/548551852 (river), type_ok=True, distance=0.912 km
- Q2381588 Finse (settlement): nominatim_name_coordinates node/6219460038 (settlement), type_ok=True, distance=0.353 km
- Q7054276 North Bridge Road (road): nominatim_name_coordinates way/478349699 (road), type_ok=True, distance=1.702 km
- Q60140 Indian subcontinent (admin_region): overpass_wikidata_tag node/5839621119 (landform), type_ok=False, distance=266.825 km
- Q192305 Indo-Gangetic Plain (landform): overpass_wikidata_tag node/5343040525 (landform), type_ok=True, distance=129.199 km
- Q271435 Vindhya Range (mountain): overpass_wikidata_tag node/5186369322 (mountain), type_ok=True, distance=454.566 km
- Q1145416 Satpura Range (mountain): overpass_wikidata_tag node/5176374122 (mountain), type_ok=True, distance=62.755 km
- Q626690 Aravalli Range (mountain): overpass_wikidata_tag node/5176374125 (mountain), type_ok=True, distance=196.565 km
- Q7639067 Suncook River (river): nominatim_name_coordinates relation/8759152 (river), type_ok=True, distance=0.013 km
- Q8531048 Moose Mountain (mountain): nominatim_name_coordinates node/12471108693 (mountain), type_ok=True, distance=0.714 km
- Q620648 Appalachian Trail (road): overpass_wikidata_tag relation/156553 (road), type_ok=True, distance=457.781 km
- Q1891156 United States Forest Service (admin_region): overpass_wikidata_tag way/621543004 (road), type_ok=False, distance=None km

### OSM unresolved spatial entities: 2629 (by type: {'admin_region': 569, 'road': 542, 'settlement': 409, 'mountain': 280, 'landform': 177, 'landmark': 170, 'river': 158, 'other_geo': 123, 'protected_area': 46, 'sea_water': 41, 'island': 37, 'lake': 31, 'unknown': 28, 'boundary': 18})

- Q442490 New Britain Trench (landform): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q7428707 Sawtooth Range (mountain): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q7534263 Skeena Country (other_geo): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q112679369 Immediate Geographic Region of Teófilo Otoni (landform): skipped: no label or no P625 to disambiguate
- Q534290 Murray–Darling basin (landform): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q3492285 South Western Slopes (admin_region): skipped: no label or no P625 to disambiguate
- Q2155625 Riverina (admin_region): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q2991077 Anglo-Scottish border (boundary): skipped: no label or no P625 to disambiguate
- Q1321468 Ozarks (mountain): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q6873574 Miri–Baram Highway (road): skipped: no label or no P625 to disambiguate
- Q14949356 Golden Parsonage (landmark): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q4785970 Archer River (river): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q659307 Jicarilla Apache (admin_region): skipped: no label or no P625 to disambiguate
- Q112679371 Immediate Geographic Region of Almenara (landform): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q6472906 Laguna Mountains (mountain): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q5560666 Gila Mountains (mountain): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q449987 Business US Highway 41 (road): skipped: no label or no P625 to disambiguate
- Q7971699 Washington Boulevard Historic District (settlement): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q9309106 Guiana Shield (mountain): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q7182738 Philadelphia Main Line (admin_region): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q7107526 Ossipee Mountains (mountain): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q630566 Catskill Mountains (mountain): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q4649522 A601(M) motorway (road): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate
- Q19889 West Coast Main Line (road): skipped: no label or no P625 to disambiguate
- Q15930904 A590 road (road): no OSM element with this wikidata tag / id; Nominatim gave no coherent candidate

## Duplicates

- Paragraph duplicates removed (exact or 5-gram Jaccard >= 0.8): 14
- Duplicate relations removed: 18
- Duplicate paragraph ids in final: 0; duplicate text hashes in final: 0

## API robustness

- Retries logged: 96; permanent failures: 29 (`logs/api_retries.jsonl`, `logs/api_failures.jsonl`)

## Manual audit (sample)

See `reports/manual_audit.csv` and `reports/manual_audit.md`.

| category | audited | correct | partially correct | wrong | precision (correct) |
|---|---|---|---|---|---|
| topological | 15 | 13 | 0 | 2 | 86.7% |
| metric | 15 | 8 | 4 | 3 | 53.3% |
| cardinal | 15 | 10 | 4 | 1 | 66.7% |
| relative_directional | 15 | 11 | 2 | 2 | 73.3% |
| approximate | 15 | 6 | 7 | 2 | 40.0% |
| directional_motion | 15 | 8 | 4 | 3 | 53.3% |
| relative | 15 | 11 | 3 | 1 | 73.3% |
