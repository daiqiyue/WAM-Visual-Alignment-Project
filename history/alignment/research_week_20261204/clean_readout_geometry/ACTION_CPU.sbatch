#!/bin/bash
#SBATCH --job-name=cosmos-readout-clean-action
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=6
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/research_week_20261204/clean_readout_geometry/actions-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/alignment" OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
phase1/envs/models/bin/python -B -u -m research_week_20261204.clean_readout_geometry.action_information
