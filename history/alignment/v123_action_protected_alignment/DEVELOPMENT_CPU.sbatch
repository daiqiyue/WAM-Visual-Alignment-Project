#!/bin/bash
#SBATCH --job-name=v123-direct-evaluation-controller
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v123_action_protected_alignment/development-cpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -B -m v123_action_protected_alignment.development --help
exec phase1/envs/models/bin/python -B -u -m v123_action_protected_alignment.development
