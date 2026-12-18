#!/bin/bash
#SBATCH --job-name=v206-local-foreground-policy
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=01:20:00
#SBATCH --output=alignment/v206_local_foreground_policy/train-%j.log
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v206_local_foreground_policy.trial
