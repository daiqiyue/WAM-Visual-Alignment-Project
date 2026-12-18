#!/bin/bash
#SBATCH --job-name=cosmos-means-transfer
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/research_week_20261204/teacher_start_stability/compare-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
python3 -B -m research_week_20261204.teacher_start_stability.compare_endpoints
