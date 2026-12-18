#!/bin/bash
#SBATCH --job-name=cosmos-camera-reliability-action
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:24:00
#SBATCH --time-min=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v484_camera_reliability_attention/gpu-%j.log
set -euo pipefail
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v484_camera_reliability_attention.study gpu "$1"
