# Collection summary

Generated 2026-11-05 23:18 by `scripts/08_report.py` from `data/final/`.

## Totals

- Final paragraphs: **3321** (complete, unedited Wikipedia paragraphs) from **2521** articles
- Accepted relations in final paragraphs: **8729** (all candidate paragraphs: 12128; a paragraph is final only if it has an accepted relation of its primary category)
- Lead paragraphs: 2412 (72.6%); other sections: {'Geography': 140, 'History': 107, 'Route description': 58, 'Route': 33, 'Location': 25, 'Description': 24, 'Course': 21, 'Course and features': 17}
- Paragraph length (chars): mean 444, min 150, max 3041
- Mentions: 38053; argument mentions (subject/object/reference): 12634
- Unique entities: 15500 (14581 with a QID, 919 unresolved names)
- Spatial QIDs: 14581; OSM link status: {'ambiguous': 1078, 'verified': 10874, 'unresolved': 2629}
- OSM methods (linked): {'overpass_wikidata_tag': 11081, 'nominatim_name_coordinates': 673, 'wikidata_osm_id_property': 105, 'qlever_osm_wikidata_tag': 93}
- Wikidata link status of argument mentions: {'verified': 10321, 'ambiguous': 1376, 'unresolved': 937}
- Wikidata link methods of argument mentions: {'article_self_name': 2040, 'hyperlink_pageprops': 5609, 'pronoun_to_article_subject': 1338, 'coreference_to_article_subject': 1113, None: 937, 'same_article_hyperlink': 922, 'hyperlink_via_redirect': 637, 'hyperlink_redirect_to_section': 38}

## Per category

| category | final paragraphs | target met | articles | relations of the category (all final paragraphs) | unique entities | WD verified (args) | OSM verified (spatial QIDs) |
|---|---|---|---|---|---|---|---|
| topological | 883 | yes | 759 | 2379 | 5274 | 81.3% | 75.4% |
| metric | 458 | yes | 418 | 1758 | 1789 | 79.1% | 77.7% |
| cardinal | 434 | yes | 407 | 2009 | 2231 | 87.0% | 75.6% |
| relative_directional | 174 | yes | 170 | 283 | 987 | 75.3% | 80.9% |
| approximate | 229 | yes | 217 | 437 | 1405 | 79.2% | 77.9% |
| directional_motion | 912 | yes | 786 | 1303 | 5736 | 82.9% | 74.9% |
| relative | 231 | yes | 216 | 560 | 1429 | 78.5% | 75.5% |

## Topics of final paragraphs (by primary category)

| category | city | river | lake | mountain | road | landmark | region |
|---|---|---|---|---|---|---|---|
| topological | 284 | 60 | 52 | 71 | 155 | 48 | 207 |
| metric | 65 | 50 | 109 | 60 | 22 | 56 | 88 |
| cardinal | 155 | 38 | 43 | 51 | 31 | 27 | 87 |
| relative_directional | 49 | 21 | 15 | 23 | 20 | 30 | 15 |
| approximate | 76 | 27 | 20 | 18 | 26 | 31 | 30 |
| directional_motion | 183 | 134 | 100 | 83 | 231 | 54 | 118 |
| relative | 84 | 15 | 21 | 21 | 23 | 21 | 46 |

## Predicates per category (accepted relations, all final paragraphs)

- **topological**: {"within": 846, "touches": 441, "part_of": 321, "crosses": 318, "contains": 223, "overlaps": 83, "intersects": 56, "disjoint": 55, "equals": 36}
- **metric**: {"distance": 601, "length": 327, "area": 274, "elevation": 210, "width": 130, "height": 111, "depth": 105}
- **cardinal**: {"north_of": 350, "south_of": 323, "east_of": 298, "west_of": 288, "southeast_of": 213, "northeast_of": 189, "northwest_of": 180, "southwest_of": 168}
- **relative_directional**: {"below": 55, "left_of": 52, "right_of": 50, "above": 47, "opposite": 45, "in_front_of": 20, "behind": 14}
- **approximate**: {"near": 289, "on_outskirts_of": 62, "in_vicinity_of": 44, "around": 39, "far_from": 3}
- **directional_motion**: {"through": 389, "via": 222, "along": 183, "into": 183, "from_to": 138, "across": 102, "towards": 86}
- **relative**: {"between": 176, "in_middle_of": 95, "surrounded_by": 85, "next_to": 78, "adjacent_to": 75, "flanked_by": 51}

## Categories below target

None: every category reached the target.

## Files

- `data/final/paragraphs.{jsonl,csv}`: paragraphs with provenance (title, URL, revid, section, index, stable id)
- `data/final/relations.{jsonl,csv}`: accepted triples with category, evidence span, checks
- `data/final/mentions.{jsonl,csv}`: entity mentions with offsets, role, type, Wikidata link
- `data/final/entities.{jsonl,csv}`: canonical entities with Wikidata and OSM records
- `data/final/osm_geometries.jsonl`: GeoJSON geometries of the OSM elements
- `data/final/by_category/<category>.jsonl`: self-contained records (paragraph + entities + relations)
- `data/final/source_manifest.csv`: revisions/paragraph indices to re-fetch exactly the same texts
