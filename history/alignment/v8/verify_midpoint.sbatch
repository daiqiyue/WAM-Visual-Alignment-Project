#!/bin/bash
#SBATCH --job-name=v8-midpoint-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v8/evidence/midpoint-verify-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export OMP_NUM_THREADS=1
phase1/envs/models/bin/python -u -m v8.preserve_midpoint --mode "${1:-augmentation_only}"
