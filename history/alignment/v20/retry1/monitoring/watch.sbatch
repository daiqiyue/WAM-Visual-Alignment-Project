#!/bin/bash
#SBATCH --job-name=v20-r1-CPU-full-observer
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=04:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v20/retry1/monitoring/watch-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -u alignment/v20/retry1/monitoring/watch.py
