#!/bin/bash
#SBATCH --job-name=background-CPU-state-cache
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/background_pair_probe/evidence/state-cache-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u alignment/background_pair_probe/cache_first_task_states.py
