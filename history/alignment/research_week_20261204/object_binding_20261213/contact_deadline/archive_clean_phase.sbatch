#!/bin/bash
#SBATCH --job-name=cosmos-phase-evidence
#SBATCH --partition=ice-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/archive-phase-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay"
python3 -Bu alignment/research_week_20261204/object_binding_20261213/contact_deadline/archive_clean_phase.py
