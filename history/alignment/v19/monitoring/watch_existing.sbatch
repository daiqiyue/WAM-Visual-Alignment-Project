#!/bin/bash
#SBATCH --job-name=v19-CPU-existing-validation-watch
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v19/monitoring/watch-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -u alignment/v19/monitoring/watch_existing.py
