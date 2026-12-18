#!/bin/bash
#SBATCH --job-name=v9-control2000-summary
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v9/evaluation/evidence/summary-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export MPLCONFIGDIR="/tmp/researcher_v9_completed_figures_${SLURM_JOB_ID}"
phase1/envs/models/bin/python -u -m v9.evaluation.analyze_control
phase1/envs/models/bin/python -u -m v9.evaluation.compare_recipes
phase1/envs/models/bin/python -u -m v9.evaluation.plot_completed_comparison
