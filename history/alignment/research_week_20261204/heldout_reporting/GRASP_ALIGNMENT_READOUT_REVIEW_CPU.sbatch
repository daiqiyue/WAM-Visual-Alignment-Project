#!/bin/bash
#SBATCH --job-name=cosmos-clean-grasp-review
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:09:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/heldout_reporting/grasp-review-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu -m research_week_20261204.heldout_reporting.grasp_alignment_readout_report "$@"
