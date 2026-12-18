#!/bin/bash
#SBATCH --job-name=cosmos-mechanics-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/research_week_20261204/background_mechanics/report-%j.log
set -euo pipefail
base=alignment/research_week_20261204/background_mechanics
python3 -B "$base/summarize.py" controls
python3 -B "$base/summarize.py" teacher
python3 -B "$base/compare.py" mean_teacher
