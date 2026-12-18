#!/bin/bash
#SBATCH --job-name=v9-training-loss-summary
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v9/evidence/training-summary-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export MPLCONFIGDIR="/tmp/researcher_v9_training_figures_${SLURM_JOB_ID}"
phase1/envs/models/bin/python -u -m v9.orchestration.training_summary
