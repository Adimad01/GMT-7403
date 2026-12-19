# Step 2 — From text to predicate to triplet

**Question.** Given a sentence and two places it mentions, which formal predicate holds,
giving a triplet `(subject, predicate, object)`? We build one *specialist* per relation
family and compare prompting strategies, fine-tuning, and entity attributes.
**Started with the topological family**; cardinal, relative and the others follow the
same recipe.

## Quick start (GPU server)

```bash
bash data/wikipedia/rebuild_osm_geometries.sh                          # once, after a clone
python3 02_text_to_triplets/scripts/build_wikipedia_splits.py --family topological
python3 02_text_to_triplets/tests/test_step2.py                        # offline, no GPU
setsid nohup bash 02_text_to_triplets/scripts/run_grid.sh topological < /dev/null &
```

Progress: `tail -f 02_text_to_triplets/logs/grid-topological-*.log`.
The grid can be relaunched at any time; it resumes where it stopped.

## Data (`data/topological/`)

Built by [`scripts/build_wikipedia_splits.py`](scripts/build_wikipedia_splits.py) from
the Wikipedia corpus (`data/wikipedia/raw/relations.jsonl`).

| split | rows | use |
|---|---:|---|
| train | 1,656 | LoRA fine-tuning |
| val | 360 | few-shot demonstrations, adapter epoch selection |
| eval (test) | 361 | every reported number; frozen by `eval_manifest.json` (sha256) |

- **Split by article**: no Wikipedia article has rows in two splits, so the test wording
  is never seen in training. Stratified by predicate: each of the 9 labels is in all splits.
- One row = the sentence, the subject and object names (Wikidata label), the gold predicate.
- 9 predicates: within 846 · touches 440 · part_of 320 · crosses 318 · contains 223 ·
  overlaps 83 · intersects 56 · disjoint 55 · equals 36 (whole corpus).

## Experiment grid

5 strategies × 4 arms = 20 cells, gpt-oss-20b, seed 1, on the 361 test rows.

| arm | weights | prompt |
|---|---|---|
| base | gpt-oss-20b | sentence |
| base + attributes | gpt-oss-20b | sentence + entity attributes |
| LoRA | LoRA trained on train (sentence) | sentence |
| LoRA + attributes | LoRA trained on train (with attributes) | sentence + entity attributes |

Strategies (same prompts as phase 1): `zero_shot`, `few_shot` (3 demos from val),
`cot`, `tot` (3 branches + adjudication), `got` (3 cross-linked thoughts + synthesis).

**Attributes** = for each place: type, centre, bounding box and extent from its verified
OSM geometry (`kg_*.json`). Administrative containment and Wikidata descriptions are left
out on purpose: they often state the answer ("city in the Western Cape").

## Prompting grid on the trigger-disjoint test set

Base gpt-oss-20b (no LoRA), 16 cells on the 211 test rows of the split whose train and
test share **no spatial-relation indicator word** (`scripts/trigger_disjoint/`, val dropped):

| | sentence | sentence + OSM attributes (`--kg-mode input`) |
|---|---|---|
| zero-shot | `zero_shot`, `cot`, `tot`, `got` | same four |
| few-shot (3 demos from the trigger-disjoint train rows) | `few_shot`, `few_shot_cot`, `few_shot_tot`, `few_shot_got` | same four |

`few_shot_cot/tot/got` are `cot/tot/got` with the `few_shot` worked examples after the
task header; nothing else changes. OSM attributes cover 223 of the 348 test entities.

```bash
python3 02_text_to_triplets/scripts/build_trigger_disjoint_eval.py --src <split dir>   # already done, files committed
setsid nohup bash 02_text_to_triplets/scripts/run_prompting_grid.sh < /dev/null &
tail -f 02_text_to_triplets/logs/prompting-trigger_disjoint-*.log
```

Prompt v2 (default since 2026-12-16): detailed header defining every label, `part_of`
removed from the allowed answers and from the demo pool (the test set has no part_of row).
Results: `results_trigger_disjoint_v2/`. The first run (prompt v1, all 9 labels) stays in
`results_trigger_disjoint/`; rerun it with `PROMPT_VERSION=v1 LABELS_EXCLUDE= KG_MODES="none input" bash ...`.
The facts arm is now `--kg-mode full` (`scripts/build_full_kg.py`): OSM geometry summary and
tags plus Wikidata (instance of, country, continent, area, length, elevation, ...). Located in,
part of, shares border with, next to water, descriptions and aliases are left out, and any
fact naming the other place of the question is dropped at prompt time.

Fine-tuned arm: `scripts/run_finetuned_grid.sh` trains two LoRA adapters on the
trigger-disjoint train rows (1,676 after setting aside the 297 part_of rows), in the
zero-shot v2 format, one on the sentence only and one with OSM + Wikidata facts
(`kg_trigger_disjoint_train_full.json`), then runs the full 16-cell grid (8 prompts x {sentence, + facts}) with each: 32 cells.
Few-shot demos come from the same train rows, so few-shot + LoRA shows the adapter
text it was trained on.

## Metrics

Accuracy with 95 % Wilson interval, macro-F1, per-label precision / recall / F1,
confusion matrix (`results/<family>/<strategy>/<arm>/metrics.json`), and paired McNemar
tests with Holm correction between strategies (`results/<family>_comparison.*`).

## Non-LLM controls (test split)

`python3 02_text_to_triplets/scripts/baselines.py --family topological`

| control | accuracy | macro-F1 |
|---|---:|---:|
| majority class | 35.2 % | 5.8 % |
| bag of words, names masked | 78.1 % | 50.6 % |
| trigger phrase lookup | **98.1 %** | **98.9 %** |

**Caution.** The corpus labels were assigned from the trigger phrase by a regex lexicon,
so looking up the trigger almost reproduces them. A model that scores near 98 % here is
mostly recovering the lexicon, not reasoning about space. To measure real ability we need
a test subset whose labels do not come from the lexicon: human-checked labels, or
labels computed from OSM geometry (DE-9IM), or both.

## Code

| path | what |
|---|---|
| `src/triplet_eval/` | phase-1 evaluation package, adapted: data, strategies, runner, metrics, LoRA fine-tuning |
| `scripts/build_wikipedia_splits.py` | dataset, splits, manifests, attributes |
| `scripts/run_grid.sh` | fine-tune the two adapters, then run the 20 cells, then report |
| `scripts/baselines.py` | non-LLM controls |
| `tests/test_step2.py` | offline tests (mock model) |
| `run.py` | pipeline interface (step 1 output → triplets), to be wired to the chosen specialist |
