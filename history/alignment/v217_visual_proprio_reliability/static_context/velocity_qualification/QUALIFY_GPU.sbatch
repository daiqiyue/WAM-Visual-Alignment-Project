#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-surface-gradient
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=92G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v217_visual_proprio_reliability/static_context/velocity_qualification/qualification-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v217_visual_proprio_reliability.surface_velocity_qualification
