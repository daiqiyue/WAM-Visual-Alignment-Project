#!/bin/bash
#SBATCH --job-name=cosmos-complete-baseline-comparison
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:12:00
#SBATCH --output=alignment/research_week_20261204/baseline_development_complete/slurm-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts" OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-researcher-baseline-"$SLURM_JOB_ID"
phase1/envs/models/bin/python -B -u -m research_week_20261204.baseline_development_complete.report
