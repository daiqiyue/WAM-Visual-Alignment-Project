#!/bin/bash
#SBATCH --job-name=cosmos-broad-long-headless
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=5
#SBATCH --mem=30G
#SBATCH --time=01:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/heldout_reporting/broad-headless-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
export out="$PWD/alignment/research_week_20261204/heldout_reporting/broad_headless_CPU_$SLURM_JOB_ID"
export python_bin="$PWD/phase1/envs/models/bin/python" module=research_week_20261204.heldout_reporting.broad_headless_qualification
mkdir "$out"
"$python_bin" -Bu -m "$module" stage "$out"
seq 0 4 | xargs -n 1 -P "$SLURM_CPUS_PER_TASK" bash -c \
    '"$python_bin" -Bu -m "$module" qualify "$out" "$1" > "$out/part-$1.log" 2>&1' _
"$python_bin" -Bu -m "$module" verify "$out"
