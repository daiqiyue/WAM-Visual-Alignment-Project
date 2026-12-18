#!/bin/bash
#SBATCH --job-name=cosmos-mean-only-physics
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=alignment/research_week_20261204/scene_retrieval_alignment/mean-only-physics-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
out="$PWD/alignment/research_week_20261204/scene_retrieval_alignment/mean_only_physics_$SLURM_JOB_ID"
mkdir "$out"
pids=()
for task in 4 6 8; do
    phase1/envs/models/bin/python -Bu -m research_week_20261204.scene_retrieval_alignment.mean_only_physics "$task" "$out" > "$out/task-$task.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
phase1/envs/models/bin/python -Bu -m research_week_20261204.scene_retrieval_alignment.mean_only_physics seal "$out"
