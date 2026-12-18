#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-overlap-midpoint-direct
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v290_overlap_action_fusion/direct-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
exec phase1/envs/models/bin/python -B -u -m v290_overlap_action_fusion.closed_loop score "${SLURM_ARRAY_TASK_ID:-0}"
