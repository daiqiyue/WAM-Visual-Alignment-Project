#!/bin/bash
#SBATCH --job-name=cosmos-svam-opt100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=alignment/evidence/svam-optimization-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/alignment/env_overlay${PYTHONPATH:+:$PYTHONPATH}"
phase1/envs/models/bin/python -u alignment/scripts/train_svam.py --mode svam_cosmos --distill-updates 2 --action-updates 2 --run-label smoke
phase1/envs/models/bin/python -u alignment/scripts/train_svam.py --mode svam_cosmos --distill-updates 100 --action-updates 100
phase1/envs/models/bin/python -u alignment/scripts/train_svam.py --mode svam_structure_control --distill-updates 0 --action-updates 100
