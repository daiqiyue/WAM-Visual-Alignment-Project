#!/bin/bash
#SBATCH --job-name=v134-wrist-basis-budget-control
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v134_wrist_appearance_basis/budget-controller-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
phase1/envs/models/bin/python -B -u -m v134_wrist_appearance_basis.budget_extension
