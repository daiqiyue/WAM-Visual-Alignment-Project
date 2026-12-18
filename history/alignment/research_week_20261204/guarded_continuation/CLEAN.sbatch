#!/bin/bash
#SBATCH --job-name=cosmos-guarded-clean-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=pace-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:24:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/guarded_continuation/clean-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
mode="$1"
if [[ "$mode" == "summarize" ]]; then
    exec phase1/envs/models/bin/python -Bu -m research_week_20261204.guarded_continuation.clean_validate summarize
fi
task=${SLURM_ARRAY_TASK_ID:-$2}
out="$PWD/alignment/research_week_20261204/guarded_continuation/clean_${task}_CPU_$SLURM_JOB_ID"
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.guarded_continuation.clean_validate task --task "$task" --out "$out"
