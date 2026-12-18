#!/bin/bash
#SBATCH --job-name=cosmos-wrist-camera-followup
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=01:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/camera_geometry_gate/wrist_only/camera-control-%j.log
set -euo pipefail
node=${SLURMD_NODENAME:-$(hostname -s)}
printf 'Follow-up node %s physical GPU %s\n' "$node" "$SLURM_JOB_GPUS"
if [ "$node" = compute-node ] && [ "$SLURM_JOB_GPUS" = 1 ]; then
    echo 'GPU 1 failed the pre-action RGB reset check twice. Exiting before policy work.' >&2
    exit 92
fi
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
phase1/envs/models/bin/python -Bu -m research_week_20261204.camera_geometry_gate.wrist_only.followup_control run "$1"
