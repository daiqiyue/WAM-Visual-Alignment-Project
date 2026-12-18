#!/bin/bash
#SBATCH --job-name=v188-inference-grounded-restore-retry
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=alignment/v188_inference_grounded_policy/recover-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
exec phase1/envs/models/bin/python -B -u -m v188_inference_grounded_policy.checkpoint_recovery recover
