# Predicate balance

Generated 2026-11-05 23:19 by `scripts/10_balance_predicates.py status`.
Target of a predicate = count of the most frequent predicate of its category in the frozen version (data/final/relations.jsonl as of 2026-11-05 06:50).

| category | predicate | frozen | target | now | remaining | % of target |
|---|---|---|---|---|---|---|
| topological | within | 288 | 288 | 846 | 0 | 293.8% |
| topological | crosses | 60 | 288 | 318 | 0 | 110.4% |
| topological | touches | 58 | 288 | 441 | 0 | 153.1% |
| topological | part_of | 47 | 288 | 321 | 0 | 111.5% |
| topological | contains | 36 | 288 | 223 | 65 | 77.4% |
| topological | overlaps | 15 | 288 | 83 | 205 | 28.8% |
| topological | disjoint | 3 | 288 | 55 | 233 | 19.1% |
| topological | intersects | 2 | 288 | 56 | 232 | 19.4% |
| topological | equals | 0 | 288 | 36 | 252 | 12.5% |
| metric | distance | 181 | 181 | 601 | 0 | 332.0% |
| metric | length | 106 | 181 | 327 | 0 | 180.7% |
| metric | area | 63 | 181 | 274 | 0 | 151.4% |
| metric | elevation | 62 | 181 | 210 | 0 | 116.0% |
| metric | width | 31 | 181 | 130 | 51 | 71.8% |
| metric | height | 17 | 181 | 111 | 70 | 61.3% |
| metric | depth | 6 | 181 | 105 | 76 | 58.0% |
| cardinal | north_of | 123 | 123 | 350 | 0 | 284.6% |
| cardinal | south_of | 95 | 123 | 323 | 0 | 262.6% |
| cardinal | east_of | 79 | 123 | 298 | 0 | 242.3% |
| cardinal | west_of | 69 | 123 | 288 | 0 | 234.1% |
| cardinal | northeast_of | 51 | 123 | 189 | 0 | 153.7% |
| cardinal | southwest_of | 44 | 123 | 168 | 0 | 136.6% |
| cardinal | northwest_of | 30 | 123 | 180 | 0 | 146.3% |
| cardinal | southeast_of | 20 | 123 | 213 | 0 | 173.2% |
| relative_directional | opposite | 36 | 36 | 45 | 0 | 125.0% |
| relative_directional | right_of | 28 | 36 | 50 | 0 | 138.9% |
| relative_directional | above | 24 | 36 | 47 | 0 | 130.6% |
| relative_directional | left_of | 23 | 36 | 52 | 0 | 144.4% |
| relative_directional | below | 10 | 36 | 55 | 0 | 152.8% |
| relative_directional | in_front_of | 8 | 36 | 20 | 16 | 55.6% |
| relative_directional | behind | 7 | 36 | 14 | 22 | 38.9% |
| approximate | near | 150 | 150 | 289 | 0 | 192.7% |
| approximate | on_outskirts_of | 20 | 150 | 62 | 88 | 41.3% |
| approximate | in_vicinity_of | 14 | 150 | 44 | 106 | 29.3% |
| approximate | around | 8 | 150 | 39 | 111 | 26.0% |
| approximate | far_from | 1 | 150 | 3 | 147 | 2.0% |
| directional_motion | through | 164 | 164 | 389 | 0 | 237.2% |
| directional_motion | into | 59 | 164 | 183 | 0 | 111.6% |
| directional_motion | via | 33 | 164 | 222 | 0 | 135.4% |
| directional_motion | from_to | 29 | 164 | 138 | 26 | 84.1% |
| directional_motion | along | 28 | 164 | 183 | 0 | 111.6% |
| directional_motion | across | 24 | 164 | 102 | 62 | 62.2% |
| directional_motion | towards | 16 | 164 | 86 | 78 | 52.4% |
| relative | between | 66 | 66 | 176 | 0 | 266.7% |
| relative | next_to | 37 | 66 | 78 | 0 | 118.2% |
| relative | adjacent_to | 33 | 66 | 75 | 0 | 113.6% |
| relative | in_middle_of | 28 | 66 | 95 | 0 | 143.9% |
| relative | flanked_by | 11 | 66 | 51 | 15 | 77.3% |
| relative | surrounded_by | 9 | 66 | 85 | 0 | 128.8% |

Coverage of targets (capped at target): 5534/7389 (74.9%). Predicates at target: 31/49.
