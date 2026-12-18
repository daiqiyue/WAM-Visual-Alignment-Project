#!/bin/bash
#SBATCH --job-name=v195-clean-action-response
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=alignment/v195_clean_action_response/screen-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v195_clean_action_response.screen
