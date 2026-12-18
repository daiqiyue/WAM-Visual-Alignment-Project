#!/bin/bash
#SBATCH --job-name=cosmos-long-confirm-finish
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/heldout_reporting/confirmation-finish-%j.log
set -euo pipefail
w=alignment/research_week_20261204/heldout_reporting
exec 9> "$w/confirmation_finish.guard"
flock -n 9
test -s "$w/confirmation_policy_lock.json"
table="$w/confirmation_jobs.tsv"
while true; do
    if [[ $(wc -l < "$table") -eq 8 ]]; then
        if [[ -s "$w/confirmation_report_job.txt" ]]; then
            exit 0
        fi
        count=$(squeue -h -r -u "$USER" -o '%i' | wc -l)
        if (( count < 50 )); then
            dependencies=$(cut -f2 "$table" | paste -s -d:)
            if job=$(sbatch --parsable --dependency=afterok:"$dependencies" "$w/CONFIRM_REPORT.sbatch"); then
                printf '%s\n' "$job" | tee "$w/confirmation_report_job.txt"
                exit 0
            fi
        fi
    else
        # The first launcher already locked the policy and records every submitted slot.
        if ! bash "$w/CONFIRM_DISPATCH.sbatch"; then
            printf '%s\n' 'Slurm did not accept a missing shard on this attempt.'
        fi
    fi
    sleep 45
done
