#!/bin/bash
#SBATCH --job-name=cosmos-motion-readout-contrast
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:17:00
#SBATCH --output=alignment/v433_motion_readout_development/contrast-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v433_motion_readout_development.contrast
