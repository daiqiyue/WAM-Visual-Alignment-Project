#!/bin/bash
#SBATCH --job-name=cosmos-expanded-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/clean_appearance_router/expanded-report-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.expanded_panel_report --final
