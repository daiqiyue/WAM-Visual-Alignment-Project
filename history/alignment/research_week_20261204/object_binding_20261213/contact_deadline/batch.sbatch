#!/bin/bash
#SBATCH --job-name=cosmos-cup-contact-batch
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/batch-%j.log
set -euo pipefail
base=alignment/research_week_20261204/object_binding_20261213/contact_deadline
slots=("$@")
if (( ${#slots[@]} == 0 )); then
    slots=(0 1 2 3 4 5 6 7 8 10 11 12 13 14 15)
fi
export SLURM_ARRAY_JOB_ID="$SLURM_JOB_ID"
failed=0
pids=()
slotids=()
flush() {
    local i
    for i in "${!pids[@]}"; do
        if wait "${pids[i]}"; then
            printf 'Slot %s completed\n' "${slotids[i]}"
        else
            printf 'Slot %s failed\n' "${slotids[i]}"
            failed=1
        fi
    done
    pids=()
    slotids=()
}
for slot in "${slots[@]}"; do
    SLURM_ARRAY_TASK_ID="$slot" bash "$base/replay.sbatch" > "$base/replay-${SLURM_JOB_ID}_$slot.log" 2>&1 &
    pids+=("$!")
    slotids+=("$slot")
    if (( ${#pids[@]} == 5 )); then
        flush
    fi
done
flush
exit "$failed"
