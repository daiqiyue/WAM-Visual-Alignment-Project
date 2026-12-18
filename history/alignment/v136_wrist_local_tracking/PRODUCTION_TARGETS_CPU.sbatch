#!/bin/bash
#SBATCH --job-name=v136-matched-track-labels
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v136_wrist_local_tracking/production-targets-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v136_wrist_local_tracking.production_targets
