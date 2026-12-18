#!/bin/bash
#SBATCH --job-name=v16-CPU-retained-pair-and-curves
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v16/monitoring/milestone-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/alignment:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -u -m v16.monitoring.audit_milestone --through "$V16_THROUGH"
phase1/envs/models/bin/python -u -m v16.monitoring.make_progress --through "$V16_THROUGH"
