#!/bin/bash
#SBATCH --job-name=v17-CPU-existing-v16-videos
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v17/diagnostics/v16_fixed_video_review/extract-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -u alignment/v17/diagnostics/v16_fixed_video_review/extract.py
