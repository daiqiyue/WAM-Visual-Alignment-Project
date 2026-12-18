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
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
mkdir -p "$out/plus"
phase1/envs/models/bin/python -Bu "$base/cameras.py" plus "$out/plus" > "$out/plus.log" 2>&1
test -f "$base/CPU_7548906/clean/clean_cameras.json"
ln -s ../CPU_7548906/clean "$out/clean"
phase1/envs/models/bin/python -Bu "$base/score.py" "$out"
