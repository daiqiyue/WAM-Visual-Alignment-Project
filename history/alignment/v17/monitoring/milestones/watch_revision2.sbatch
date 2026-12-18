#!/bin/bash
#SBATCH --job-name=v17-CPU-milestone-dispatch
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v17/monitoring/milestones/watch-revision2-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 -u alignment/v17/monitoring/milestones/watch_revision2.py
