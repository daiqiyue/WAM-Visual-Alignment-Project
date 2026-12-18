#!/bin/bash
#SBATCH --job-name=cosmos-phase-visual-readback
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:14:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/phase-visual-readback-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
base=alignment/research_week_20261204/object_binding_20261213/contact_deadline
phase1/envs/models/bin/python -Bu "$base/verify_phase_visual.py" "$1" "$2"
