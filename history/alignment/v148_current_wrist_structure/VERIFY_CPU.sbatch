#!/bin/bash
#SBATCH --job-name=v148-wrist-relation-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v148_current_wrist_structure/verify-%j.log
set -euo pipefail
python3 -B alignment/v148_current_wrist_structure/verify.py "$1"
