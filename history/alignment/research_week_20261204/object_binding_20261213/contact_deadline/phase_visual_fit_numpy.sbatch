#!/bin/bash
#SBATCH --job-name=cosmos-phase-visual-fit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:16:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/phase-visual-fit-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
base=alignment/research_week_20261204/object_binding_20261213/contact_deadline
phase1/envs/models/bin/python -Bu "$base/phase_visual_fit_numpy.py" --features "$1"
