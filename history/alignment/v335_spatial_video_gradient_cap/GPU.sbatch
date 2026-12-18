#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-spatial-cap
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v335_spatial_video_gradient_cap/gpu-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v335_spatial_video_gradient_cap.experiment "$@"
