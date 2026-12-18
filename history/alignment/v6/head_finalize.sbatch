#!/bin/bash
#SBATCH --job-name=v6-head-summary
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v6/evidence/head-summary-%j.log
set -euo pipefail
export MPLCONFIGDIR=/tmp/researcher_v6_matplotlib OMP_NUM_THREADS=1
phase1/envs/models/bin/python alignment/v6/plot_adequacy_progress.py
phase1/envs/models/bin/python alignment/v6/plot_progress.py
python3 alignment/v6/refresh_report.py
sacct -j 6854248 -nP -X --format=JobIDRaw,State,ElapsedRaw,ExitCode
