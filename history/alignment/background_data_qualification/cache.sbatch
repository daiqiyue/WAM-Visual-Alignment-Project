#!/bin/bash
#SBATCH --job-name=background-CPU-data-qualify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --array=1-9%3
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/background_data_qualification/evidence/cache-%A_%a.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u alignment/background_data_qualification/cache.py --task "$SLURM_ARRAY_TASK_ID"
