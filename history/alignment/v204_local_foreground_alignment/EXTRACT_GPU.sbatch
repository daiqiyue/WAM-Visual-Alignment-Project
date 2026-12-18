#!/bin/bash
#SBATCH --job-name=v204-native-local-foreground
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=65G
#SBATCH --time=01:05:00
#SBATCH --array=0-1%2
#SBATCH --no-requeue
#SBATCH --output=alignment/v204_local_foreground_alignment/extract-%A_%a.log
set -euo pipefail
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=2
phase1/envs/models/bin/python -B -u -m v204_local_foreground_alignment.extract
