#!/bin/bash
#SBATCH --job-name=cosmos-appearance-case-audit-par
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=alignment/research_week_20261204/clean_appearance_router/fresh-audit-parallel-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
base="$PWD/alignment/research_week_20261204/clean_appearance_router"
phase1/envs/models/bin/python -Bu -m research_week_20261204.clean_appearance_router.fresh_audit_parallel "$base/fresh_audit_$SLURM_JOB_ID.json"
