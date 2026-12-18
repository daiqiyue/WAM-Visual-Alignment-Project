#!/bin/bash
#SBATCH --job-name=cosmos-spatial-reg-replay
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=5
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/spatial_camera_registration/replay-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
module=research_week_20261204.spatial_camera_registration.replay
out="$PWD/alignment/research_week_20261204/spatial_camera_registration/replay_CPU_$SLURM_JOB_ID"
pids=()
for task in 0 1 2 3 4; do
    phase1/envs/models/bin/python -Bu -m "$module" replay "$out" "$task" &
    pids+=("$!")
done
failed=0
for child in "${pids[@]}"; do wait "$child" || failed=1; done
if ((failed)); then exit 1; fi
phase1/envs/models/bin/python -Bu -m "$module" report "$out"
