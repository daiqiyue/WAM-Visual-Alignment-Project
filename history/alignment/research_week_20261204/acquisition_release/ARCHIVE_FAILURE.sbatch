#!/bin/bash
#SBATCH --job-name=cosmos-acq-empty-save
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:30:00
#SBATCH --output=alignment/research_week_20261204/acquisition_release/failed-archive-%j.log
set -eu
export PYTHONPATH="$PWD/alignment" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m research_week_20261204.acquisition_release.archive_failure
