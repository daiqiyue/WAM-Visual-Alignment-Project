#!/bin/bash
#SBATCH --job-name=cosmos-replica-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/clean_appearance_router/replica-evidence-archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.archive_replicated_panel
