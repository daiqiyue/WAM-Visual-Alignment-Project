#!/bin/bash
#SBATCH --job-name=v42-path-preflight-v2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=alignment/v42/logs/path-preflight-v2-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -u -m v42.preflight_execution_v2 "$@"
