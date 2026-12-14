# Classification criteria for the seven spatial-relation categories

The unit that receives a category is the **relation instance** (one trigger in
one sentence, with its arguments), not the paragraph. A paragraph is filed under
the category it was collected for (`primary_category`). It is kept only if it
contains at least one accepted relation of that category. Its other relations
are listed in `categories_present`.

The categories are made disjoint **lexically and by precedence**:

1. Each trigger pattern of `config/spatial_lexicon.yaml` belongs to exactly one
   category.
2. When two trigger matches overlap in a text, the **longest** match wins. On an
   exact tie, the category order wins: metric > topological > cardinal >
   relative directional > relative > approximate > directional/motion.
   Examples:
   - "within walking distance of" is approximate, not topological "within";
   - "around 5 km" is metric, not approximate "around";
   - "250 m above sea level" is metric, not relative-directional "above";
   - "4 km across" is metric (width), not motion "across".
3. One composite case is allowed on purpose. A metric distance whose phrase
   contains a compass point, such as "14 km northwest of Turin", produces **two**
   relations on the same reference: `distance` (metric) and `northwest_of`
   (cardinal). This is recorded in `composite_of`.

General conditions for every category:

- Both arguments are explicit in the same sentence as the trigger. A
  coreference ("the town", "It") counts as explicit and is flagged
  `support = coreference`.
- An argument that is a hyperlink must point to a Wikidata item that is a place
  (see the spatial typing in `src/spatialcorpus/wikidata.py`). People, events,
  works and organisations without coordinates are not arguments.
- A capitalised name without a hyperlink can be an argument, with status
  `unresolved`.
- Metric relations need a number and a unit.

## 1. Topological

**Definition:** a static set-theoretic or boundary relation between two places,
without a direction, a distance or a configuration word.

| canonical predicate | typical triggers |
|---|---|
| `within` | located/situated/lies in, within, inside, "a town in", "is in", enclosed by, included in |
| `part_of` | is/forms part of |
| `contains` | contains, encompasses, encloses, includes |
| `touches` | borders, bordered by, bounded by, shares a border with, on the border of |
| `crosses` | crosses, spans, crossed by |
| `intersects` | intersects |
| `overlaps` | overlaps, straddles, extends into |
| `equals` | coterminous / coextensive with, coincides with |
| `disjoint` | outside (of), beyond the limits of |

Not topological:
- "next to", "adjacent to" and "adjoins" are relative;
- "in the north of" is cardinal;
- "in the middle of" is relative;
- "through" and "across" are motion.

The verbs "crosses" and "intersects" describe a static line/area relation. The
prepositions "through" and "across" describe a path. This is the user's
taxonomy: "crosses" is topological, "through" is motion.

## 2. Metric

**Definition:** a quantitative measure with a number and a unit.

| predicate | triggers |
|---|---|
| `distance` | N km (direction) of / from / away from / outside B; at a distance of N km from B |
| `length` | N km long, a length of N km, stretches / runs / flows for N km |
| `area` | area of N km², covers N ha, N km² in area |
| `width` | N m wide / across, width of N m |
| `height` | N m high / tall, height / prominence of N m |
| `elevation` | elevation / altitude of N m, N m above sea level, rises to N m |
| `depth` | depth of N m, N m deep |

- `distance` relates two places.
- The other predicates relate a place to a quantity literal. The object is
  `quantity = {value, unit, text}`.

## 3. Cardinal

**Definition:** an absolute direction with one of the 8 compass points (N, NE,
E, SE, S, SW, W, NW). Matching is case-sensitive, so that proper names ("North
Sea", "West Virginia", "Northern Ireland") do not fire.

| predicate | triggers |
|---|---|
| `<dir>_of` (external) | north of B, to the north of B, due west of B, bounded on the north by B (reversed), "bordered by B to the north" (reversed), "to the north lies B" (reversed) |
| `<dir>_of`, qualifier `inside_reference` (internal forms, merged into `<dir>_of` on 2026-11-05) | in the north of B, northern part / shore / end / edge / slopes of B, in northern B |

The reversed forms produce `(B, north_of, subject)`, because B is the entity
that lies to the north.

## 4. Relative directional

**Definition:** a direction defined relative to the reference object or to an
observer, not to the compass.

| predicate | triggers |
|---|---|
| `left_of` / `right_of` | on the left/right bank (side, shore) of, on/to the left/right of |
| `in_front_of` | in front of |
| `behind` | behind, at the back/rear of |
| `above` | above, high above, atop, on top of |
| `below` | below, beneath, underneath |
| `opposite` | opposite, across from, on the opposite / other / far side (bank, shore) of |

- "above/below sea level" is metric.
- "upstream/downstream" and "overlooks" are not in the lexicon, to keep the
  criteria crisp.

## 5. Approximate

**Definition:** vague proximity or remoteness, without a number.

| predicate | triggers |
|---|---|
| `near` | near, nearby, close to, not far from, a short distance from, within easy/walking reach/distance of |
| `far_from` | far from, far away from, remote from, distant from |
| `around` | around B (not followed by a number) |
| `in_vicinity_of` | in the vicinity / neighbourhood / environs / surroundings of |
| `on_outskirts_of` | on the outskirts / fringes / periphery of |

## 6. Directional / motion

**Definition:** the path or movement of a figure, or the course of a linear
feature, relative to a reference.

| predicate | triggers |
|---|---|
| `towards` | towards, toward, leads/heads to |
| `along` | along (not "along with", not "alongside") |
| `across` | across (not "across from") |
| `through` | through, traverses |
| `via` | via |
| `into` | flows / empties / drains / discharges / runs / continues (word) into |
| `from_to` | from A to B (ternary, both ends needed) |

## 7. Relative

**Definition:** the configuration of a figure with respect to one or several
references.

| predicate | triggers |
|---|---|
| `between` | between A and B (ternary) |
| `adjacent_to` | adjacent to, adjoining, adjoins, abuts |
| `next_to` | next to, beside, alongside |
| `surrounded_by` | surrounded / encircled / ringed / hemmed in by; "X surrounds B" (reversed) |
| `flanked_by` | flanked by |
| `in_middle_of` | in / at the middle / centre / heart / midst of |

## Argument attachment (deterministic)

See `src/spatialcorpus/relations.py`.

**Object / reference (B).** B is the first eligible mention after the trigger.
At most an article, two lowercase non-function words and "of" may separate
them, e.g. "north of the historic town of X". Coordinated lists ("through A, B
and C") give one triple per item. If no linked mention is found there, a
capitalised name right after the trigger becomes an `unlinked` mention.

**Subject (A).** A is found by the first of these rules that applies:
1. the first eligible mention of the clause before the trigger (the clause
   starts at the sentence start or at the last ";");
2. if a relative pronoun (", which", ", where") lies between that mention and
   the trigger, the mention just before the pronoun instead;
3. otherwise, a self-name or coreference after the trigger ("Located north of
   Y, the town ...");
4. otherwise, no subject. The relation is **rejected** (implicit subject).

**Roles.**
- `subject` is the located figure.
- `reference` is the ground of locative, directional, path and configuration
  predicates.
- `object` is the second figure of the symmetric or converse predicates
  `contains`, `crosses`, `intersects`, `overlaps`, `touches` and `equals`.

## Changes of 2026-11-05 (user request)

- **`on_boundary_between` removed.** "On the border between A and B" is now read
  by the relative pattern `between`.
- **Internal cardinal forms merged.** `in_<dir>_part_of` is merged into
  `<dir>_of`. The internal reading is still traceable: these relations keep
  their `pattern_id` (`car_in_the_dir_of`, `car_part_of`, `car_in_dirern`,
  `car_in_the_dir_rev`) and carry `qualifier = "inside_reference"`. The
  geometric bearing check skips them.
