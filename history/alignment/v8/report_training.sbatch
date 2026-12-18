#!/bin/bash
#SBATCH --job-name=v8-training-summary
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v8/evidence/training-summary-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export MPLCONFIGDIR="/tmp/researcher_v8_mpl_${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/researcher_v8_cache_${SLURM_JOB_ID}"
phase1/envs/models/bin/python -u -m v8.summarize_training
