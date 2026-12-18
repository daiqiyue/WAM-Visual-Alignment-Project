#!/bin/bash
#SBATCH --job-name=v13-CPU-auto-evaluate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v13/evidence/auto_evaluate-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export CUDA_VISIBLE_DEVICES=""
python -m v13.orchestration.submit --phase evaluation
