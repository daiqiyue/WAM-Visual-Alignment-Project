#!/bin/bash
#SBATCH --job-name=v159-carried-region-continue
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v159_carried_region_alignment/followup-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
phase1/envs/models/bin/python -B -u -m v159_carried_region_alignment.production
exec phase1/envs/models/bin/python -B -u -m v159_carried_region_alignment.development
