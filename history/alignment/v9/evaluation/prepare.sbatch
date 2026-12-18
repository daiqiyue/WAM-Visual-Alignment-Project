#!/bin/bash
#SBATCH --job-name=v9-training-control-gate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/v9/evaluation/evidence/gate-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/phase1"
phase1/envs/models/bin/python -u -m v9.evaluation.prepare
