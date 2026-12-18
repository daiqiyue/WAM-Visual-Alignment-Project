#!/bin/bash
#SBATCH --job-name=cosmos-release-timing
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=alignment/research_week_20261204/release_orientation/release-timing-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
dest="$PWD/alignment/research_week_20261204/release_orientation/release_timing_clean_$SLURM_JOB_ID"
mkdir "$dest"
pids=()
for task in 0 1; do
    phase1/envs/models/bin/python -Bu -m research_week_20261204.release_orientation.release_timing_clean "$task" "$dest" > "$dest/task-$task.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
test "$failed" -eq 0
phase1/envs/models/bin/python -Bu -m research_week_20261204.release_orientation.release_timing_clean seal "$dest"
