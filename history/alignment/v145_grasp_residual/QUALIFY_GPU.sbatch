#!/bin/bash
#SBATCH --job-name=v145-grasp-local-spatial-residual
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v145_grasp_residual/qualify-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
phase1/envs/models/bin/python -B -u -m v145_grasp_residual.qualify
