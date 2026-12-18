#!/bin/bash
#SBATCH --job-name=cosmos-rgb-depth-guard
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v400_rgb_occlusion_guard/gpu-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v400_rgb_occlusion_guard.study run
