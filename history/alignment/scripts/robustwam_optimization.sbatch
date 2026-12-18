#!/bin/bash
#SBATCH --job-name=cosmos-robust-opt100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=alignment/evidence/robustwam-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -u alignment/scripts/train_robustwam.py --updates 2 --run-label v2_smoke
phase1/envs/models/bin/python -u alignment/scripts/train_robustwam.py --updates 100 --run-label v2_optimization100 --resume alignment/outputs/robustwam_cosmos/seed0/v2_smoke/latest.pt
