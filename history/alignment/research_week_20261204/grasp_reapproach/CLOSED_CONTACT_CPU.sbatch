#!/bin/bash
#SBATCH --job-name=cosmos-clean-closed-contacts
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=9G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_reapproach/closed-contact-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disable
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/config-Q16"
if [[ "$1" == run ]]; then
    exec phase1/envs/models/bin/python -Bu -m research_week_20261204.grasp_reapproach.closed_contact_support run "${SLURM_ARRAY_TASK_ID:-$2}"
fi
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.grasp_reapproach.closed_contact_support "$1"
