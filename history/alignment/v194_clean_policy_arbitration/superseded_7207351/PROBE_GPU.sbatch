#!/bin/bash
#SBATCH --job-name=v194-clean-policy-selection
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=75G
#SBATCH --time=00:45:00
#SBATCH --array=0-2%3
#SBATCH --output=alignment/v194_clean_policy_arbitration/probe-%A_%a.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v194_clean_policy_arbitration.experiment
