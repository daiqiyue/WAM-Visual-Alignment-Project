#!/bin/bash
#SBATCH --job-name=cosmos-pilot1000-seed0
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=alignment/evidence/pilot1000-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/alignment/scripts${PYTHONPATH:+:$PYTHONPATH}"
phase1/envs/models/bin/python -u -c 'from stage_robot import stage_robot; stage_robot()'
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
for mode in continued_baseline frozen_video_baseline; do
  phase1/envs/models/bin/python -u alignment/scripts/train_baseline.py --mode "$mode" --updates 1000 --action-update lora --learning-rate 1e-5 --run-label v2_pilot1000 --resume "alignment/outputs/$mode/seed0/v2_optimization100/latest.pt"
done
for mode in svam_cosmos svam_structure_control; do
  phase1/envs/models/bin/python -u alignment/scripts/train_svam.py --mode "$mode" --distill-updates 0 --action-updates 1000 --action-update lora --learning-rate 1e-5 --run-label v2_pilot1000 --resume "alignment/outputs/$mode/seed0/v2_optimization100/latest.pt" --decoupler-checkpoint "alignment/outputs/$mode/seed0/decouplers.pt"
done
phase1/envs/models/bin/python -u alignment/scripts/train_robustwam.py --updates 1000 --run-label v2_pilot1000 --resume alignment/outputs/robustwam_cosmos/seed0/v2_optimization100/latest.pt
phase1/envs/models/bin/python -u alignment/scripts/train_agra.py --updates 1000 --run-label v2_pilot1000 --resume alignment/outputs/agra_cosmos/seed0/v2_optimization100/latest.pt
