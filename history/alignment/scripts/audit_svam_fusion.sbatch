#!/bin/bash
#SBATCH --job-name=cosmos-svam-influence
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/evidence/svam-influence-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/alignment/env_overlay${PYTHONPATH:+:$PYTHONPATH}"
phase1/envs/models/bin/python -u alignment/scripts/audit_svam_fusion.py "$@"
