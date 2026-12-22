#!/usr/bin/env bash
# Run a family's whole step-2 plan to the end, resuming on its own after any stop.
#
#   FAM=cardinal setsid nohup bash 02_text_to_triplets/scripts/run_all.sh < /dev/null > /dev/null 2>&1 &
#
# Runs, in order (each grid already skips finished rows):
#   prompting  run_prompting_grid.sh   base model, 8 prompts x {sentence, facts}
#   finetuned  run_finetuned_grid.sh   LoRA fine-tune + 8 prompts
# Override with GRIDS="finetuned" or GRIDS="prompting finetuned swapped" (swapped =
# both grids on the cardinal swapped probe).
#
# Why: the hub stops the whole server (idle culling / time limit), which kills every
# process however it was started, and a crashed cell (out of memory, CUDA error) is
# only retried on the next launch. This script
#   * reruns a grid until a pass ends with no failed cell (MAX_PASSES, default 3);
#   * leaves a note in ~/.step2_autoresume that the server start hook
#     (install_autoresume.sh) reads, so the plan restarts by itself the next time the
#     server starts; the note is removed once every grid is done;
#   * holds a lock, so two copies never run at once.
# Progress: tail -f 02_text_to_triplets/logs/run_all-$FAM.log
set -u
FAM="${FAM:-topological}"
GRIDS="${GRIDS:-prompting finetuned}"
MAX_PASSES="${MAX_PASSES:-3}"
STEP="$(cd "$(dirname "$0")/.." && pwd)"
NOTE="$HOME/.step2_autoresume"
mkdir -p "$STEP/logs"
LOG="$STEP/logs/run_all-$FAM.log"
exec 9>"$STEP/logs/.run_all.lock"
if ! flock -n 9; then
    echo "$(date -Is) run_all already running; nothing to do" >>"$LOG"; exit 0
fi
exec >>"$LOG" 2>&1
echo "=== $(date -Is) run_all  fam=$FAM  grids=[$GRIDS]  host=$(hostname)"
# what the start hook relaunches if the server is stopped before the end
printf 'cd %q && FAM=%q GRIDS=%q MAX_PASSES=%q setsid nohup bash %q < /dev/null > /dev/null 2>&1 &\n' \
    "$(dirname "$STEP")" "$FAM" "$GRIDS" "$MAX_PASSES" "$STEP/scripts/run_all.sh" > "$NOTE"

run_grid() {   # $1 = grid name; extra env comes from the caller
    local script
    case "$1" in
        prompting) script=run_prompting_grid.sh ;;
        finetuned) script=run_finetuned_grid.sh ;;
        *) echo "unknown grid $1"; return 1 ;;
    esac
    local pass rc before
    for pass in $(seq 1 "$MAX_PASSES"); do
        # wait for a run started by hand to finish instead of failing on it
        while pgrep -f "triplet_eval.cli (run|finetune)" >/dev/null; do
            echo "$(date -Is) another triplet_eval run is active; waiting"; sleep 300
        done
        before=$(ls -t "$STEP/logs" | grep -E '^(prompting|finetuned)-' | head -1)
        echo "--- $(date -Is) $1 pass $pass"
        bash "$STEP/scripts/$script" < /dev/null; rc=$?
        local glog; glog=$(ls -t "$STEP/logs" | grep -E '^(prompting|finetuned)-' | head -1)
        if [ "$rc" -ne 0 ]; then
            echo "$(date -Is) $1 exited with $rc (log $glog)"; sleep 60; continue
        fi
        if [ -n "$glog" ] && [ "$glog" != "$before" ] && grep -q "CELL FAILED" "$STEP/logs/$glog"; then
            echo "$(date -Is) $1: failed cells in $glog; another pass reruns only those rows"; continue
        fi
        echo "$(date -Is) $1 complete"; return 0
    done
    echo "$(date -Is) $1 still has failures after $MAX_PASSES passes; see the grid logs"; return 1
}

ok=1
for g in $GRIDS; do
    if [ "$g" = swapped ]; then
        EVAL_SET=trigger_disjoint_swapped FAM="$FAM" run_grid prompting || ok=0
        EVAL_SET=trigger_disjoint_swapped ADAPTER="adapters/${FAM}_trigger_disjoint_v2" FAM="$FAM" \
            run_grid finetuned || ok=0
    else
        FAM="$FAM" run_grid "$g" || ok=0
    fi
done
if [ "$ok" = 1 ]; then
    rm -f "$NOTE"; echo "=== $(date -Is) all grids done"
else
    echo "=== $(date -Is) finished with failures; the note stays so the next start retries"
fi
