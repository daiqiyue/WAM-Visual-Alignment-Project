#!/bin/bash
#SBATCH --job-name=v14-overlap-preflight
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v14/evaluation_overlap/jobs/preflight-%j.log
set -euo pipefail
ulimit -c 0
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -u -m v14.evaluation_overlap.preflight
