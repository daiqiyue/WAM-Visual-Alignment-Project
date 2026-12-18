#!/bin/bash
#SBATCH --job-name=cosmos-compensated-sensor-actions
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=00:25:00
#SBATCH --time-min=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v482_motion_compensated_sensor/gpu-%j.log
set -euo pipefail
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v482_motion_compensated_sensor.study gpu "$1"
