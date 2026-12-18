#!/bin/bash
#SBATCH --job-name=cosmos-clean-arbitration
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=00:55:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/scene_retrieval_alignment/arbitration-%j.log
set -euo pipefail
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -Bu -m research_week_20261204.scene_retrieval_alignment.arbitration_calibrate
