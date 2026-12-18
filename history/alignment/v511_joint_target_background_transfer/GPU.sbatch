#!/bin/bash
#SBATCH --job-name=cosmos-joint-target-bg
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --constraint=platinum8462y+
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --time-min=00:22:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v511_joint_target_background_transfer/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -B -u -m v499_authorized_ice_evaluation.dispatch preflight
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
phase1/envs/models/bin/python -B -u -m v511_joint_target_background_transfer.probe run "$1"
