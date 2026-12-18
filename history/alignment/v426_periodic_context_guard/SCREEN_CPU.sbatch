#!/bin/bash
#SBATCH --job-name=cosmos-periodic-context-start
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/v426_periodic_context_guard/pixels-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v426_periodic_context_guard.screen freeze
