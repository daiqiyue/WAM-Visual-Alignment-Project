#!/bin/bash
#SBATCH --job-name=v16-CPU-all80-figure-and-pairing
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v16/monitoring/completed_development/analysis-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u -m v16.monitoring.completed_development.analyze
