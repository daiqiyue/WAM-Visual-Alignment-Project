#!/bin/bash
#SBATCH --job-name=cosmos-structural-clean-actions
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=88G
#SBATCH --time=00:35:00
#SBATCH --time-min=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v396_structural_sensor_history/clean-actions-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v396_structural_sensor_history.clean_action run
