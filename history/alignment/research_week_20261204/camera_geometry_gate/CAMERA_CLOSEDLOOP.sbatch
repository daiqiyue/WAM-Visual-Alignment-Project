#!/bin/bash
#SBATCH --job-name=cosmos-camera-gate-panel
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=01:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/camera_geometry_gate/camera-panel-%j.log
set -euo pipefail
if [ "$#" -eq 2 ]; then
    test "$1" = 0
    if [ ! -f alignment/research_week_20261204/camera_geometry_gate/camera_closedloop_lock.json ]; then
        export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
        phase1/envs/models/bin/python -Bu -m research_week_20261204.camera_geometry_gate.camera_closedloop freeze "$2"
    fi
fi
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
phase1/envs/models/bin/python -Bu -m research_week_20261204.camera_geometry_gate.camera_closedloop run "$1"
