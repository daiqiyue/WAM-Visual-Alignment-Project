#!/bin/bash
#SBATCH --job-name=v7-control-summary
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v7/evidence/control-summary-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" OMP_NUM_THREADS=1
phase1/envs/models/bin/python -u -m v7.analyze_control
