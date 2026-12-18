#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-contact-transfer
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --array=0-9%10
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v217_visual_proprio_reliability/contact_observability/background_transfer/replay-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/lib64/ImageMagick-6"
exec phase1/envs/models/bin/python -B -u -m v217_visual_proprio_reliability.contact_transfer --task "$SLURM_ARRAY_TASK_ID"
