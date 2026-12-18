#!/bin/bash
#SBATCH --job-name=cosmos-clean-static-feature-train
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v370_clean_static_feature_alignment/train-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
phase1/envs/models/bin/python -B -u -m v370_clean_static_feature_alignment.experiment "$@"
