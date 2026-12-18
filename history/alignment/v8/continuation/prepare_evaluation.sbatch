#!/bin/bash
#SBATCH --job-name=v8-4000-control-gate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/v8/continuation/evidence/gate-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u -m v8.continuation.prepare_evaluation "$@"
