#!/bin/bash
#SBATCH --job-name=cosmos-appearance-fresh-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/clean_appearance_router/fresh-archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
base="$PWD/alignment/research_week_20261204/clean_appearance_router"
if [ ! -f "$base/fresh_panel_results/reset_recovery_audit.json" ]; then
    phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.fresh_reset_recovery final
fi
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.archive_fresh_panel
