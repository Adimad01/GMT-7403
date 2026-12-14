#!/usr/bin/env bash
# Step 2 experiment grid for one relation family (default: topological).
#
#   setsid nohup bash 02_text_to_triplets/scripts/run_grid.sh topological < /dev/null &
#
# Safe to relaunch at any time: fine-tuning resumes from its last checkpoint and
# evaluation never recomputes a finished row. Output goes to a timestamped log
# under 02_text_to_triplets/logs/.
#
# Grid = 5 prompting strategies x 4 model arms, on the frozen test split:
#
#   arm             weights                          prompt
#   base            gpt-oss-20b                      sentence only
#   base + attr     gpt-oss-20b                      sentence + entity attributes
#   lora            LoRA trained on sentence only    sentence only
#   lora + attr     LoRA trained with attributes     sentence + entity attributes
#
# Strategies: zero_shot, few_shot (3 demos from the validation split), cot, tot, got.
set -u
FAM="${1:-topological}"
SEEDS="${SEEDS:-1}"
STRATEGIES="${STRATEGIES:-zero_shot few_shot cot tot got}"
BACKEND="${BACKEND:-hf}"

cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export USE_TF=0 USE_JAX=0 TF_CPP_MIN_LOG_LEVEL=3 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
mkdir -p logs
LOG="logs/grid-${FAM}-$(date '+%Y%m%d-%H%M%S').log"
exec >>"$LOG" 2>&1
echo "log: $LOG" >&2
echo "=== $(date -Is) grid $FAM  seeds=[$SEEDS]  strategies=[$STRATEGIES]  backend=$BACKEND"

if pgrep -f "triplet_eval.cli (run|finetune)" >/dev/null; then
    echo "another run is active:"; pgrep -af "triplet_eval.cli"; exit 2
fi

python3 -m triplet_eval.cli verify || { echo "data verification FAILED"; exit 3; }

finished() { python3 -c "import json,sys; sys.exit(0 if json.load(open('$1/trainer_state.json')).get('finished') else 1)" 2>/dev/null; }

# 1. LoRA specialists (one per family; with and without attributes)
if [ "$BACKEND" = hf ]; then
    finished "adapters/$FAM" || python3 -m triplet_eval.cli finetune -r "$FAM" -v
    finished "adapters/${FAM}_kg" || python3 -m triplet_eval.cli finetune -r "$FAM" --kg-mode input -v
fi

# 2. Evaluation grid
for s in $STRATEGIES; do
    run() { echo "--- $(date -Is) $s $*"; python3 -m triplet_eval.cli run -r "$FAM" -s "$s" --seeds $SEEDS --backend "$BACKEND" "$@"; }
    run
    run --kg-mode input
    if [ "$BACKEND" = hf ]; then
        run --adapter "adapters/$FAM"
        run --adapter "adapters/${FAM}_kg" --kg-mode input
    fi
done

# 3. Metrics and comparison
python3 -m triplet_eval.cli evaluate
python3 -m triplet_eval.cli report --per-label --pairwise \
    --csv "results/${FAM}_comparison.csv" --json "results/${FAM}_comparison.json"
python3 scripts/baselines.py --family "$FAM"
echo "=== $(date -Is) done"
