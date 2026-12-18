#!/bin/bash
#SBATCH --job-name=v145-residual-qualification-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v145_grasp_residual/verify-%j.log
set -euo pipefail
python3 -B alignment/v145_grasp_residual/verify.py
