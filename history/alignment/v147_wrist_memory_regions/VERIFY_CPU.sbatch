#!/bin/bash
#SBATCH --job-name=v147-wrist-feature-swap-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v147_wrist_memory_regions/verify-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u alignment/v147_wrist_memory_regions/verify.py
