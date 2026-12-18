#!/bin/bash
#SBATCH --job-name=v20-r1-CPU-all40-paired-videos
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v20/retry1/diagnostics/all_case_videos/extract-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -u alignment/v20/retry1/diagnostics/all_case_videos/extract.py
