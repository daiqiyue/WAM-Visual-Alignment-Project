#!/bin/bash
#SBATCH --job-name=cosmos-kinematic-visual
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/kinematic_camera_calibration/visual-%j.log
set -euo pipefail
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=disable
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
phase1/envs/models/bin/python -Bu -m research_week_20261204.kinematic_camera_calibration.visual run
