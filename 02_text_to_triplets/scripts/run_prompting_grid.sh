#!/usr/bin/env bash
# Prompting grid of gpt-oss-20b (base weights, no LoRA) on the trigger-disjoint test set.
#
#   setsid nohup bash 02_text_to_triplets/scripts/run_prompting_grid.sh < /dev/null &
#
# 16 cells = 8 prompts x {sentence only, sentence + OSM attributes}:
#   zero-shot: zero_shot, cot, tot, got
#   few-shot : few_shot, few_shot_cot, few_shot_tot, few_shot_got   (3 pinned demos
#              from the trigger-disjoint train rows, so no demo shares a trigger word
#              with the test row)
#   facts    : --kg-mode full = OSM type, centre, bounding box, extent, OSM tags and
#              Wikidata statements of each place (scripts/build_full_kg.py)
#
# Resumable: relaunch at any time, finished rows are never recomputed. Cheap cells
# first so partial results arrive early. Override the order or subset with
#   STRATEGIES="cot few_shot_cot" bash ...
# Evaluate on the original 361-row test set instead with EVAL_SET=eval.
set -u
FAM="${FAM:-topological}"
SEEDS="${SEEDS:-1}"
BACKEND="${BACKEND:-hf}"
STRATEGIES="${STRATEGIES:-zero_shot few_shot cot few_shot_cot tot few_shot_tot got few_shot_got}"
# none = sentence only; full = sentence + OSM geometry/tags + Wikidata facts;
# input = sentence + OSM geometry summary only (the first run's OSM arm).
KG_MODES="${KG_MODES:-none full}"
export SPATIAL_EVAL_SET="${EVAL_SET:-trigger_disjoint}"
# v2 = detailed prompt (label definitions), part_of removed from the allowed labels.
# Each prompt version writes to its own results directory, so v1 results are kept.
export SPATIAL_PROMPT_VERSION="${PROMPT_VERSION:-v2}"
# part_of has no test row in the topological set; cardinal keeps all 8 labels.
DEFAULT_EXCLUDE=""; [ "$FAM" = topological ] && DEFAULT_EXCLUDE="part_of"
export SPATIAL_LABELS_EXCLUDE="${LABELS_EXCLUDE-$DEFAULT_EXCLUDE}"
OUT="results_${SPATIAL_EVAL_SET}"; [ "$SPATIAL_PROMPT_VERSION" = v1 ] || OUT="${OUT}_${SPATIAL_PROMPT_VERSION}"
export SPATIAL_RESULTS_DIR="${SPATIAL_RESULTS_DIR:-$OUT}"

cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export USE_TF=0 USE_JAX=0 TF_CPP_MIN_LOG_LEVEL=3 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
mkdir -p logs
LOG="logs/prompting-${SPATIAL_EVAL_SET}-${SPATIAL_PROMPT_VERSION}-$(date '+%Y%m%d-%H%M%S').log"
exec >>"$LOG" 2>&1
echo "log: $LOG" >&2
echo "=== $(date -Is) prompting grid  set=$SPATIAL_EVAL_SET  prompt=$SPATIAL_PROMPT_VERSION  kg=[$KG_MODES]  excluded=[$SPATIAL_LABELS_EXCLUDE]  out=$SPATIAL_RESULTS_DIR  strategies=[$STRATEGIES]  backend=$BACKEND"

if pgrep -f "triplet_eval.cli (run|finetune)" >/dev/null; then
    echo "another run is active:"; pgrep -af "triplet_eval.cli"; exit 2
fi
python3 -m triplet_eval.cli verify || { echo "data verification FAILED"; exit 3; }

for s in $STRATEGIES; do
    for kg in $KG_MODES; do
        echo "--- $(date -Is) $s kg=$kg"
        python3 -m triplet_eval.cli run -r "$FAM" -s "$s" --seeds $SEEDS \
            --backend "$BACKEND" --kg-mode "$kg" --save-traces
    done
done

python3 -m triplet_eval.cli evaluate
python3 -m triplet_eval.cli report --per-label --pairwise \
    --csv "${SPATIAL_RESULTS_DIR}/${FAM}_comparison.csv" \
    --json "${SPATIAL_RESULTS_DIR}/${FAM}_comparison.json"
echo "=== $(date -Is) done"
