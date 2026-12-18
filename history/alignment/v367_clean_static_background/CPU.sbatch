#!/bin/bash
#SBATCH --job-name=cosmos-clean-static-background
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v367_clean_static_background/atlas-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
exec phase1/envs/models/bin/python -B -u alignment/v367_clean_static_background/atlas.py run
