#!/bin/bash
#SBATCH --job-name=cosmos-dev-verified-slot-watch
#SBATCH --partition=ice-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=06:05:00
#SBATCH --output=alignment/research_week_20261204/reset_recovery_7540260/slots-%j.log
set -euo pipefail
python3 -Bu alignment/research_week_20261204/reset_recovery_7540260/watch_slots.py
