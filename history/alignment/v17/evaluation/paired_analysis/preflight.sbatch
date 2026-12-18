#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --no-requeue
#SBATCH --job-name=v17-CPU-paired-preflight
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v17/evaluation/paired_analysis/preflight-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u -m v17.evaluation.paired_analysis.preflight
