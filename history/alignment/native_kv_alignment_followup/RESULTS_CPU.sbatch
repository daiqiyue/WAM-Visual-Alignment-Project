#!/bin/bash
#SBATCH --job-name=cosmos-native-kv-complete-results
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_alignment_followup/results-cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="/tmp/researcher-native-kv-results-${SLURM_JOB_ID}"
phase1/envs/models/bin/python -B -u -m native_kv_alignment_followup.results_review
