#!/bin/bash
#SBATCH --job-name=cosmos-verify-matched-phase
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=9G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/pose_matched/verify-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
base=alignment/research_week_20261204/object_binding_20261213
visual=/path/to/reports/cosmos_contact_deadline_recovery_20261214
export PYTHONPATH="$PWD/$base/learned_handoff:$PWD/$base/contact_deadline:$PWD/alignment:$visual"
phase1/envs/models/bin/python -Bu "$base/pose_matched/verify.py" "$1" "$2"
