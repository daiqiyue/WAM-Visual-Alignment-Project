#!/bin/bash
#SBATCH --job-name=cosmos-independent-residual-physics
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/first_grasp_confirmation/residual-physics-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
work="$PWD/alignment/research_week_20261204/first_grasp_confirmation"
module=research_week_20261204.first_grasp_confirmation.residual_physics
if [[ "$1" != run ]]; then
    exec phase1/envs/models/bin/python -Bu -m "$module" "$1"
fi
slot=${SLURM_ARRAY_TASK_ID:-$2}
exec phase1/envs/models/bin/python -Bu -m "$module" run --slot "$slot" --out "$work/residual_${slot}_CPU_$SLURM_JOB_ID"
