#!/bin/bash
#SBATCH --job-name=cosmos-kv-qualified-supervisor
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=18:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_weight_followup/renderer_reset_diagnosis_7282829/qualified-tail-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -u -m native_kv_weight_followup.renderer_reset_diagnosis_7282829.qualified_resume supervisor
