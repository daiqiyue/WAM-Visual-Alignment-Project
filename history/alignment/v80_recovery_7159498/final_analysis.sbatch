#!/bin/bash
#SBATCH --job-name=v80-paired-analysis-recovered
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v80_recovery_7159498/final-analysis-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -u alignment/v80_native7500_evaluation/paired_analysis/analyze.py --check
phase1/envs/models/bin/python -u alignment/v80_native7500_evaluation/paired_analysis/analyze.py
python3 -u -m v80_recovery_7159498.cost_audit
