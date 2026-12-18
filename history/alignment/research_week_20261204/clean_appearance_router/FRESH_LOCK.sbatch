#!/bin/bash
#SBATCH --job-name=cosmos-appearance-fresh-lock
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/research_week_20261204/clean_appearance_router/fresh-lock-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
base="$PWD/alignment/research_week_20261204/clean_appearance_router"
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.fresh_panel_plan "$base/fresh_audit_$1.json"
