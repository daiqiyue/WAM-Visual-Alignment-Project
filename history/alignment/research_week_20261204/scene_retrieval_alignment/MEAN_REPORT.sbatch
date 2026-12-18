#!/bin/bash
#SBATCH --job-name=cosmos-mean-layout-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/scene_retrieval_alignment/mean-report-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -Bu -m research_week_20261204.scene_retrieval_alignment.mean_control archive
