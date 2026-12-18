#!/bin/bash
#SBATCH --job-name=cosmos-clean-feedback
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=alignment/research_week_20261204/clean_feedback/run-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
base="$PWD/alignment/research_week_20261204/clean_feedback"
out="$base/CPU_$SLURM_JOB_ID"
mkdir -p "$out/smoke"
python_bin="$PWD/phase1/envs/models/bin/python"
module=research_week_20261204.clean_feedback.run
"$python_bin" -Bu -m "$module" smoke --task 0 --out "$out/smoke"
export python_bin module out
seq 0 9 | xargs -n 1 -P "$SLURM_CPUS_PER_TASK" bash -c \
    '"$python_bin" -Bu -m "$module" run --task "$1" --out "$out" > "$out/part-$1.log" 2>&1' _
"$python_bin" -Bu -m "$module" summary --out "$out"
