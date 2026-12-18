#!/bin/bash
#SBATCH --job-name=v199-matched-action-rerank
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/v199_visual_response_residual/rerank-control-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v199_visual_response_residual.rerank_controls "$1"
