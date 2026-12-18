#!/bin/bash
#SBATCH --job-name=cosmos-posttrain-video
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/evidence/posttrain-video-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/alignment/scripts"
phase1/envs/models/bin/python -u -c 'from stage_robot import stage_robot; stage_robot()'
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -u alignment/scripts/generate_posttraining_previews.py
