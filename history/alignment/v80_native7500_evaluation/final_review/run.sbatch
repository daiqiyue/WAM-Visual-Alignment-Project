#!/bin/bash
#SBATCH --job-name=v80-completed-results-review
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v80_native7500_evaluation/final_review/CPU-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="/tmp/researcher_v80_final_review_${SLURM_JOB_ID}"
phase1/envs/models/bin/python -u alignment/v80_native7500_evaluation/final_review/report.py
