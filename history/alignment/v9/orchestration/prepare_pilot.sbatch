#!/bin/bash
#SBATCH --job-name=v9-smoke-artifact-cost-gate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/v9/evidence/pilot-gate-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/phase1"
phase1/envs/models/bin/python -u -m v9.orchestration.prepare_pilot
