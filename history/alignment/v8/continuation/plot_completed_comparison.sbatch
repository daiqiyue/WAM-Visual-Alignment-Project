#!/bin/bash
#SBATCH --job-name=v8-control4000-figures
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v8/continuation/evidence/completed-figures-%j.log
set -euo pipefail
export MPLCONFIGDIR="/tmp/researcher_v8_completed_figures_${SLURM_JOB_ID}"
phase1/envs/models/bin/python -u alignment/v8/continuation/plot_completed_comparison.py
