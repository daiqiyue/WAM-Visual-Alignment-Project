#!/bin/bash
#SBATCH --job-name=cosmos-clean-router-fit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/clean_outcome_router/fit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
base="$PWD/alignment/research_week_20261204/clean_outcome_router"
out="$base/fit_$SLURM_JOB_ID"
mkdir "$out"
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_outcome_router.fit train "$out/weights.json"
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_outcome_router.fit validate "$out/weights.json" "$out/validation"
