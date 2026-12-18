#!/bin/bash
#SBATCH --job-name=v146-wrist-20k-direct-eval-claim-key
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v146_wrist_correspondence_scale/evaluation-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/lib64/ImageMagick-6"
phase1/envs/models/bin/python -B -u -m v146_wrist_correspondence_scale.recover_evaluation_claim --shard "$1"
