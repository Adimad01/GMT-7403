#!/usr/bin/env bash
# Same 8 prompts as run_prompting_grid.sh, answered by LoRA-fine-tuned gpt-oss-20b.
#
#   setsid nohup bash 02_text_to_triplets/scripts/run_finetuned_grid.sh < /dev/null &
#   FAM=cardinal setsid nohup bash 02_text_to_triplets/scripts/run_finetuned_grid.sh < /dev/null &
#
# By default only the sentence-only adapter is trained and run (the facts-trained adapter
# was dropped for topological on 2026-12-20). FACTS_ADAPTER=1 adds it back.
#
# 1. Two adapters, trained on the trigger-disjoint TRAIN rows (part_of rows set aside),
#    in the zero-shot v2 prompt format, LoRA r16, 3 epochs:
#      adapters/topological_trigger_disjoint_v2          sentence only
#      adapters/topological_trigger_disjoint_v2_kgfull   sentence + OSM + Wikidata facts
# 2. Each adapter x the full 16-cell grid (8 prompts x {sentence, sentence + facts}),
#    16 cells per adapter (32 with FACTS_ADAPTER=1). Result directories:
#      plain adapter: seed1_lora (sentence), seed1_lora_kgfull (+ facts)
#      facts adapter: seed1_lorakgfull (sentence), seed1_lorakgfull_kgfull (+ facts)
# Results land beside the base-model cells in results_trigger_disjoint_v2/, and the
# report compares all of them. Resumable at every step: relaunch after any interruption.
set -u
FAM="${FAM:-topological}"
SEEDS="${SEEDS:-1}"
STRATEGIES="${STRATEGIES:-zero_shot few_shot cot few_shot_cot tot few_shot_tot got few_shot_got}"
export SPATIAL_EVAL_SET="${EVAL_SET:-trigger_disjoint}"
export SPATIAL_PROMPT_VERSION="${PROMPT_VERSION:-v2}"
# part_of has no test row in the topological set; cardinal keeps all 8 labels.
DEFAULT_EXCLUDE=""; [ "$FAM" = topological ] && DEFAULT_EXCLUDE="part_of"
export SPATIAL_LABELS_EXCLUDE="${LABELS_EXCLUDE-$DEFAULT_EXCLUDE}"
export SPATIAL_RESULTS_DIR="${SPATIAL_RESULTS_DIR:-results_${SPATIAL_EVAL_SET}_${SPATIAL_PROMPT_VERSION}}"
# ADAPTER reuses an adapter trained for another set, e.g. the cardinal swapped probe:
#   FAM=cardinal EVAL_SET=trigger_disjoint_swapped ADAPTER=adapters/cardinal_trigger_disjoint_v2 bash ...
A="${ADAPTER:-adapters/${FAM}_${SPATIAL_EVAL_SET}_${SPATIAL_PROMPT_VERSION}}"

cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export USE_TF=0 USE_JAX=0 TF_CPP_MIN_LOG_LEVEL=3 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
mkdir -p logs
LOG="logs/finetuned-${SPATIAL_EVAL_SET}-${SPATIAL_PROMPT_VERSION}-$(date '+%Y%m%d-%H%M%S').log"
exec >>"$LOG" 2>&1
echo "log: $LOG" >&2
echo "=== $(date -Is) fine-tuned grid  set=$SPATIAL_EVAL_SET  prompt=$SPATIAL_PROMPT_VERSION  excluded=[$SPATIAL_LABELS_EXCLUDE]  out=$SPATIAL_RESULTS_DIR  adapters=$A{,_kgfull}"

if pgrep -f "triplet_eval.cli (run|finetune)" >/dev/null; then
    echo "another run is active:"; pgrep -af "triplet_eval.cli"; exit 2
fi
python3 -m triplet_eval.cli verify || { echo "data verification FAILED"; exit 3; }

finished() { python3 -c "import json,sys; sys.exit(0 if json.load(open('$1/trainer_state.json')).get('finished') else 1)" 2>/dev/null; }
echo "--- $(date -Is) fine-tune (sentence only)"
finished "$A" || python3 -m triplet_eval.cli finetune -r "$FAM" -v || exit 4
if [ "${FACTS_ADAPTER:-0}" = 1 ]; then
    echo "--- $(date -Is) fine-tune (sentence + OSM + Wikidata)"
    finished "${A}_kgfull" || python3 -m triplet_eval.cli finetune -r "$FAM" --kg-mode full -v || exit 4
fi

for s in $STRATEGIES; do
    ADS="$A"; [ "${FACTS_ADAPTER:-0}" = 1 ] && ADS="$A ${A}_kgfull"
    for ad in $ADS; do
        for kg in none full; do
            echo "--- $(date -Is) $s adapter=$(basename "$ad") kg=$kg"
            python3 -m triplet_eval.cli run -r "$FAM" -s "$s" --seeds $SEEDS \
                --backend "${BACKEND:-hf}" --adapter "$ad" --kg-mode "$kg" --save-traces
        done
    done
done

python3 -m triplet_eval.cli evaluate
python3 -m triplet_eval.cli report --per-label --pairwise \
    --csv "${SPATIAL_RESULTS_DIR}/${FAM}_comparison.csv" \
    --json "${SPATIAL_RESULTS_DIR}/${FAM}_comparison.json"
echo "=== $(date -Is) done"
