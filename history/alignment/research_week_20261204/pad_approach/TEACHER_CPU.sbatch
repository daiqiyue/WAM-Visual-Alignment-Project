#!/bin/bash
#SBATCH --job-name=cosmos-finger-approach
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=alignment/research_week_20261204/pad_approach/cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
base=alignment/research_week_20261204/pad_approach
out="$base/${1}_CPU_$SLURM_JOB_ID"
mkdir "$out"
for start in 0 5; do
    children=()
    for ((task=start;task<start+5;task++)); do
        phase1/envs/models/bin/python -Bu "$base/measure.py" "$1" "$task" "$out" > "$out/task_$task.log" 2>&1 &
        children+=("$!")
    done
    failed=0
    for child in "${children[@]}"; do wait "$child" || failed=1; done
    if ((failed)); then exit 1; fi
done
phase1/envs/models/bin/python -Bu "$base/report.py" "$out" "$1"
