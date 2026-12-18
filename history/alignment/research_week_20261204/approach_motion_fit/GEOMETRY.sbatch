#!/bin/bash
#SBATCH --job-name=cosmos-check-geometry
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=42G
#SBATCH --time=00:50:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/approach_motion_fit/geometry-%j.log
set -eu
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
base=alignment/research_week_20261204/approach_motion_fit
out="$base/geometry_$SLURM_JOB_ID"
mkdir "$out"
pids=()
for t in {0..9}; do
    phase1/envs/models/bin/python -Bu "$base/geometry.py" "$t" "$out" > "$out/part-$t.log" 2>&1 &
    pids+=("$!")
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
exit "$failed"
