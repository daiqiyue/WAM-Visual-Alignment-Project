#!/bin/bash
#SBATCH --job-name=cosmos-first-actions
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=alignment/research_week_20261204/first_action_sensitivity/cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/envs/models/bin/python -B -u alignment/research_week_20261204/first_action_sensitivity/analyze.py "$1"
phase1/envs/models/bin/python -B alignment/research_week_20261204/first_action_sensitivity/report.py "alignment/research_week_20261204/first_action_sensitivity/${1}_CPU_${SLURM_JOB_ID}"
