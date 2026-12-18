#!/bin/bash
#SBATCH --job-name=v7-eval-gate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --output=alignment/v7/evidence/evaluation-gate-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
python3 -u -m v7.prepare_evaluation
