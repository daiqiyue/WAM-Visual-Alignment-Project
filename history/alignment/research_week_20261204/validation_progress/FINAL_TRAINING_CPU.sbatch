#!/bin/bash
#SBATCH --job-name=cosmos-training-20k-comparison
#SBATCH --partition=ice-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:12:00
#SBATCH --output=alignment/research_week_20261204/validation_progress/final-training-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -B -u -m research_week_20261204.validation_progress.final_training
