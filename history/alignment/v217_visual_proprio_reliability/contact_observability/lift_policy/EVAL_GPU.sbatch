#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-contact-action
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --constraint=L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v217_visual_proprio_reliability/contact_observability/lift_policy/eval-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/lib64/ImageMagick-6"
exec phase1/envs/models/bin/python -B -u -m v217_visual_proprio_reliability.contact_lift_policy --shard "$1"
