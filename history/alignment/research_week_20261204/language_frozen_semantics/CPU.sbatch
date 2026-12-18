#!/bin/bash
#SBATCH --job-name=cosmos-text-equivalence
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/language_frozen_semantics/probe-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
phase1/envs/models/bin/python -Bu alignment/research_week_20261204/language_frozen_semantics/probe.py probe
