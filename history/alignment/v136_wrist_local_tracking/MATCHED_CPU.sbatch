#!/bin/bash
#SBATCH --job-name=v136-track-matched-decision
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v136_wrist_local_tracking/matched-controller-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
phase1/envs/models/bin/python -B -u -m v136_wrist_local_tracking.qualify --freeze
if test -f alignment/v136_wrist_local_tracking/matched_qualification_plan.json; then
    phase1/envs/models/bin/python -B -u -m v136_wrist_local_tracking.submit_matched
fi
