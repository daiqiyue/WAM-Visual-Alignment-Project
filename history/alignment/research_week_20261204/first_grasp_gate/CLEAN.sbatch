#!/bin/bash
#SBATCH --job-name=cosmos-first-grasp-clean-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=pace-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=7G
#SBATCH --time=00:22:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/first_grasp_gate/clean-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
root="$PWD/alignment/research_week_20261204/first_grasp_gate"
if [[ "$1" == "summarize" ]]; then
    exec phase1/envs/models/bin/python -Bu -m research_week_20261204.first_grasp_gate.validate summarize "$root/clean_verified.json"
fi
task=${SLURM_ARRAY_TASK_ID:-$2}
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.first_grasp_gate.validate task "$root/clean_${task}_CPU_$SLURM_JOB_ID" "$task"
