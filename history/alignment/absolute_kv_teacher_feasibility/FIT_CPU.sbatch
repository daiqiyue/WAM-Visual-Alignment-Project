#!/bin/bash
#SBATCH --job-name=cosmos-clean-absolute-kv-ridge
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/absolute_kv_teacher_feasibility/fit-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export MPLCONFIGDIR="/tmp/researcher_absolute_kv_mpl_${SLURM_JOB_ID}"
phase1/envs/models/bin/python -B -u alignment/absolute_kv_teacher_feasibility/fit.py
