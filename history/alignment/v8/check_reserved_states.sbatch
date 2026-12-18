#!/bin/bash
#SBATCH --job-name=v8-reserved-state-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v8/evidence/reserved-state-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" OMP_NUM_THREADS=1
phase1/envs/models/bin/python -u -m v8.check_reserved_states
