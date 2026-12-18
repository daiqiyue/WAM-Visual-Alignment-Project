#!/bin/bash
#SBATCH --job-name=cosmos-wrist-swap
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=alignment/research_week_20261204/final_wrist_alignment/residual-%j.log
set -euo pipefail
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m research_week_20261204.final_wrist_alignment.residual "$@"
