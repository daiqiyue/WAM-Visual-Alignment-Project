#!/bin/bash
#SBATCH --job-name=v154-long-development-controller
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=15:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v154_wrist_metric_correspondence/eval-controller-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec phase1/envs/models/bin/python -B -u -m v154_wrist_metric_correspondence.development
