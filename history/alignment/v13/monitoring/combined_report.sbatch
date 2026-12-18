#!/bin/bash
#SBATCH --job-name=v13-CPU-four-policy-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v13/matched_comparison/report-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -u alignment/v13/monitoring/compare_all.py
