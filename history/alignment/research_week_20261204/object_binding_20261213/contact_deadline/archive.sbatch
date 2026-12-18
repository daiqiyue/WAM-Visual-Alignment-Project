#!/bin/bash
#SBATCH --job-name=cosmos-deadline-evidence
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -Bu alignment/research_week_20261204/object_binding_20261213/contact_deadline/archive.py
