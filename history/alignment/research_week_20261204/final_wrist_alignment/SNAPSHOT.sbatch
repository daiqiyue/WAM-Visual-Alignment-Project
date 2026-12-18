#!/bin/bash
#SBATCH --job-name=cosmos-wrist-pair
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/final_wrist_alignment/snapshot-%j.log
set -euo pipefail
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
work=$(mktemp -d)
export WORK_SNAPSHOT="$work"
trap 'rm -rf -- "$WORK_SNAPSHOT"; cleanup_staging' EXIT
for stage in clean plus measure; do
    phase1/envs/models/bin/python -Bu -m research_week_20261204.final_wrist_alignment.background "$stage" "$work" "$1"
done
