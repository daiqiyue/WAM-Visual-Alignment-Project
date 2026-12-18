#!/bin/bash
#SBATCH --job-name=cosmos-common-v2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=alignment/evidence/common-v2-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/alignment/env_overlay${PYTHONPATH:+:$PYTHONPATH}"
for mode in continued_baseline frozen_video_baseline; do
  phase1/envs/models/bin/python -u alignment/scripts/train_baseline.py --mode "$mode" --updates 2 --action-update lora --learning-rate 1e-5 --run-label v2_smoke
  phase1/envs/models/bin/python -u alignment/scripts/train_baseline.py --mode "$mode" --updates 100 --action-update lora --learning-rate 1e-5 --run-label v2_optimization100 --resume "alignment/outputs/$mode/seed0/v2_smoke/latest.pt"
done
phase1/envs/models/bin/python -u alignment/scripts/train_svam.py --mode svam_cosmos --distill-updates 0 --action-updates 2 --action-update lora --learning-rate 1e-5 --run-label v2_smoke --decoupler-checkpoint alignment/outputs/svam_cosmos/seed0/decouplers.pt
phase1/envs/models/bin/python -u alignment/scripts/train_svam.py --mode svam_cosmos --distill-updates 0 --action-updates 100 --action-update lora --learning-rate 1e-5 --run-label v2_optimization100 --decoupler-checkpoint alignment/outputs/svam_cosmos/seed0/decouplers.pt
phase1/envs/models/bin/python -u alignment/scripts/train_svam.py --mode svam_structure_control --distill-updates 0 --action-updates 100 --action-update lora --learning-rate 1e-5 --run-label v2_optimization100
