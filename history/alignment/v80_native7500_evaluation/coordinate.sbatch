#!/bin/bash
#SBATCH --job-name=v80-evaluation-only
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=18:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v80_native7500_evaluation/coordinator-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -u -m v80_native7500_evaluation.prepare
phase1/envs/models/bin/python -u -m v80_native7500_evaluation.test_contracts
phase1/envs/models/bin/python -u -m v80_native7500_evaluation.drive
