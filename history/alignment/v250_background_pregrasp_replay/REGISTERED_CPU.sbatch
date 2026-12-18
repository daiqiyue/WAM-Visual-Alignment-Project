#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-bg-pregrasp-registered-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v250_background_pregrasp_replay/registered-audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
exec phase1/envs/models/bin/python -B -u -m v250_background_pregrasp_replay.registered_score audit "$1"
