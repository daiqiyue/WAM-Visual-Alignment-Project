#!/bin/bash
#SBATCH --job-name=v20-CPU-validation71-cache-admission
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v20/retry1/diagnostics/validation71/audit-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -u -m v20.retry1.diagnostics.validation71.audit --phase "$V20_CACHE_PHASE"
