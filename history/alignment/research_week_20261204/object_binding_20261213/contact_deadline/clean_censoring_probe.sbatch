#!/bin/bash
#SBATCH --job-name=cosmos-clean-censor-probe
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/censor-probe-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base=alignment/research_week_20261204/object_binding_20261213/contact_deadline
python3 -Bu "$base/clean_censoring_probe.py" --out "$base/clean_censoring_probe_verified.json"
