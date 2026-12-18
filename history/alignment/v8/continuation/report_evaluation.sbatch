#!/bin/bash
#SBATCH --job-name=v8-4000-control-summary
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v8/continuation/evidence/control-summary-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u -m v8.continuation.analyze_control
phase1/envs/models/bin/python -u -m v8.continuation.compare_stages
