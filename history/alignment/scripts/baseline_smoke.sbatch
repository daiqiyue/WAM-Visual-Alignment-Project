#!/bin/bash
#SBATCH --job-name=cosmos-baseline-smoke
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=alignment/evidence/baseline-smoke-%j.log
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
phase1/envs/models/bin/python alignment/scripts/train_baseline.py --mode continued_baseline --updates 2
first=$?
phase1/envs/models/bin/python alignment/scripts/train_baseline.py --mode frozen_video_baseline --updates 2
second=$?
test "$first" -eq 0 && test "$second" -eq 0
