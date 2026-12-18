#!/bin/bash
#SBATCH --job-name=cosmos-language-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/language_frozen_semantics/report-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -Bu -m research_week_20261204.language_frozen_semantics.closedloop_report "$1" "$2"
