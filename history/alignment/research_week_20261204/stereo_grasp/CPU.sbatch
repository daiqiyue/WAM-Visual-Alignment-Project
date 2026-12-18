#!/bin/bash
#SBATCH --job-name=cosmos-paired-grasp-3d
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=alignment/research_week_20261204/stereo_grasp/cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
base=alignment/research_week_20261204/stereo_grasp
out="$base/CPU_$SLURM_JOB_ID"
mkdir -p "$out/clean" "$out/plus"
phase1/envs/models/bin/python -Bu "$base/cameras.py" clean "$out/clean" > "$out/clean.log" 2>&1 &
a=$!
phase1/envs/models/bin/python -Bu "$base/cameras.py" plus "$out/plus" > "$out/plus.log" 2>&1 &
b=$!
failed=0
wait "$a" || failed=1
wait "$b" || failed=1
exit "$failed"
