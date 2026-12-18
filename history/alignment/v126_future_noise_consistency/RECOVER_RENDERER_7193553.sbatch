#!/bin/bash
#SBATCH --job-name=v126-reset-recovery
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v126_future_noise_consistency/reset-recovery-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
phase1/envs/models/bin/python -B -u -m v126_future_noise_consistency.recover_renderer_7193553
