#!/bin/bash
#SBATCH --job-name=cosmos-baseline-opt100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=alignment/evidence/baseline-optimization-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for mode in continued_baseline frozen_video_baseline; do
  phase1/envs/models/bin/python -u alignment/scripts/train_baseline.py --mode "$mode" --updates 100 --run-label optimization100 --resume "alignment/outputs/$mode/seed0/latest.pt"
done
