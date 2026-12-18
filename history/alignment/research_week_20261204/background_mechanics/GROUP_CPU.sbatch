#!/bin/bash
#SBATCH --job-name=cosmos-background-mechanics
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --output=alignment/research_week_20261204/background_mechanics/group-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable
for start in 0 3 6 9; do
    children=()
    for ((task=start; task<start+3 && task<10; task++)); do
        SLURM_ARRAY_TASK_ID="$task" phase1/envs/models/bin/python -Bu -m research_week_20261204.background_mechanics.measure "$1" > "alignment/research_week_20261204/background_mechanics/task-${SLURM_JOB_ID}-${task}.log" 2>&1 &
        children+=("$!")
    done
    failed=0
    for child in "${children[@]}"; do
        wait "$child" || failed=1
    done
    if (( failed )); then exit 1; fi
done
