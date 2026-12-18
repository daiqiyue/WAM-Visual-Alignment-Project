#!/bin/bash
#SBATCH --job-name=background-env-pairs-CPU-retry
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/background_data_qualification/evidence/environment-pairs-CPU-retry-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u -m background_data_qualification.environment_pairs_aggregate_retry
