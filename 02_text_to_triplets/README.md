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

## Cardinal family (same recipe, 2026-12-20)

8 labels: north_of, south_of, east_of, west_of, northeast_of, northwest_of, southeast_of,
southwest_of. `python3 scripts/build_wikipedia_splits.py --family cardinal` gives 2,007 rows
(train 1,398 / val 304 / eval 305) and the OSM stores.

**Trigger-disjoint split.** In a cardinal trigger the compass word is the label, so it
cannot be held out. The held-out words are the *frame* around it
(`scripts/trigger_disjoint/stems.py: cardinal_indicators`): test = the "in ..." frames
(in the north, in northern X, in the north of X) and "at the X of"; train = bare "X of",
"to the X (of)", "on the X (side of)", "X part/end/coast/... of", "bordered/bounded to the
X by". Train 1,542 / test 318 / held out 147 (same article as a test row); all 8 labels on
both sides.

```bash
python3 scripts/trigger_disjoint/load_v2.py ../data/wikipedia/raw /tmp/card cardinal
python3 scripts/trigger_disjoint/build_disjoint.py /tmp/card/corpus.csv /tmp/card cardinal
python3 scripts/build_trigger_disjoint_eval.py --src /tmp/card --family cardinal --exclude-labels
python3 scripts/build_full_kg.py --family cardinal --set trigger_disjoint
python3 scripts/build_swapped_probe.py --family cardinal       # files committed
```

**Prompt v2.** `cardinal_header` in `strategies/base.py`: direction read from subject to
object with the reverse pairs, object-first sentences ("B is bordered to the north by A"),
interior positions ("the northern part of B" = north_of), diagonals; no held-out frame
wording. All 8 labels allowed (`LABELS_EXCLUDE` defaults to empty for cardinal).

**Controls** (`scripts/baselines.py --family cardinal --split trigger_disjoint`): majority
23.9 %, bag of words 30.8 %, trigger lookup 23.9 %, compass word of the trigger **100 %**.
The silver label is the compass word, so an LLM error here is an argument-order error.
The **swapped probe** (`EVAL_SET=trigger_disjoint_swapped`) asks the same 318 questions with
subject and object swapped and the opposite label; copying the compass word scores 0 %.

```bash
FAM=cardinal setsid nohup bash 02_text_to_triplets/scripts/run_prompting_grid.sh < /dev/null &   # 16 cells, base model
FAM=cardinal setsid nohup bash 02_text_to_triplets/scripts/run_finetuned_grid.sh < /dev/null &   # LoRA + 8 cells
# optional probe, base and LoRA:
FAM=cardinal EVAL_SET=trigger_disjoint_swapped setsid nohup bash 02_text_to_triplets/scripts/run_prompting_grid.sh < /dev/null &
FAM=cardinal EVAL_SET=trigger_disjoint_swapped ADAPTER=adapters/cardinal_trigger_disjoint_v2 \
    setsid nohup bash 02_text_to_triplets/scripts/run_finetuned_grid.sh < /dev/null &
```

Results: `results_trigger_disjoint_v2/cardinal/` (and `results_trigger_disjoint_swapped_v2/`).
The LoRA grid trains only the sentence adapter by default now; `FACTS_ADAPTER=1` adds the
OSM + Wikidata adapter back.

## Metrics

Accuracy with 95 % Wilson interval, macro-F1, per-label precision / recall / F1,
confusion matrix (`results/<family>/<strategy>/<arm>/metrics.json`), and paired McNemar
tests with Holm correction between strategies (`results/<family>_comparison.*`).

## Experiment tracking (MLflow)

Every evaluation cell and every fine-tune is logged to MLflow
(`src/triplet_eval/tracking.py`). Install it once on the server:
`pip install --user "mlflow>=3.4,<4"`. Without it, or with `SPATIAL_MLFLOW=0`, runs go
on exactly as before.

| what | MLflow experiment | logged |
|---|---|---|
| `cli run` (one cell) | `step2/<family>/<eval set>` | params: strategy, seed, kg mode, adapter, prompt version, excluded labels, manifest hashes, generation settings; metrics: accuracy (+ 95 % CI), accuracy by fact, macro-F1, unparsed rate, per-level accuracy, per-label F1 / recall, running accuracy; artifacts: `run.json`, `predictions.jsonl` |
| `cli finetune` | `step2/<family>/finetune` | params: the whole `FinetuneConfig`; metrics: `train_loss` per 10 steps, `epoch_loss`; every epoch snapshot registered as a new version of `triplet-<adapter folder>-lora` (e.g. `triplet-topological_trigger_disjoint_v2-lora`), tagged with its epoch and loss |

The store is `02_text_to_triplets/mlflow.db` + `mlruns/` (gitignored; the committed
`experiments/ledger.jsonl` remains the record of last resort). Point
`MLFLOW_TRACKING_URI` at a server to share it instead. Telemetry to MLflow's servers is
switched off.

**Unattended runs.** The hub stops the whole server from time to time, which kills every
process, `nohup` or not. `scripts/run_all.sh` runs a family's grids to the end (reruns a grid
until no cell failed), and `scripts/install_autoresume.sh` (once) adds a server-start hook
that relaunches it after a stop:

```bash
bash 02_text_to_triplets/scripts/install_autoresume.sh
FAM=cardinal setsid nohup bash 02_text_to_triplets/scripts/run_all.sh < /dev/null > /dev/null 2>&1 &
tail -f 02_text_to_triplets/logs/run_all-cardinal.log
```

The server is stopped about hourly, so runs resume: a cell keeps its MLflow run id in
`results*/…/mlflow_run_id`, a fine-tune in `adapters/<name>/trainer_state.json`, and the
next session reopens the same run. An evaluation with `--adapter` is tagged with the
registered model version it used (read from `mlflow_model.json`, which fine-tuning
writes into each adapter folder).

```bash
cd 02_text_to_triplets
PYTHONPATH=src python3 scripts/mlflow_backfill.py        # load the cells already on disk, once
PUBLIC_HOST=<hub host name> bash scripts/mlflow_ui.sh    # UI on port 5000
```

On JupyterHub (jupyter-server-proxy) the script prints the UI address,
`<hub>/user/<name>/proxy/5000/`; `PUBLIC_HOST` lets MLflow accept the hub's host name.
Without the proxy, copy `mlflow.db` and `mlruns/` to a laptop and run the script there.

**Hub pyspark.** The hub image's pyspark crashes on import under Python 3.10, and
`import mlflow` probes for it. The pipeline hides it (`tracking._hide_broken_pyspark`),
and `mlflow_ui.sh` puts `shims/` (a pyspark that raises ImportError) first on
PYTHONPATH. For any other MLflow command there:
`PYTHONPATH=02_text_to_triplets/shims python3 -m mlflow …`.

Pick the best epoch after evaluating, then mark it:

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///02_text_to_triplets/mlflow.db")
mlflow.MlflowClient().set_registered_model_alias("triplet-topological-lora", "champion", 2)
model = mlflow.pyfunc.load_model("models:/triplet-topological-lora@champion")  # base + adapter
```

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
| `src/triplet_eval/tracking.py`, `scripts/mlflow_backfill.py` | MLflow tracking and model registry, loading past results |
| `tests/test_step2.py` | offline tests (mock model) |
| `run.py` | pipeline interface (step 1 output → triplets), to be wired to the chosen specialist |
