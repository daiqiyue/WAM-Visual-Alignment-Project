#!/bin/bash
#SBATCH --job-name=cosmos-native-kv-learning-review
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_alignment_followup/review-cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="/tmp/researcher-native-kv-mpl-${SLURM_JOB_ID}"
phase1/envs/models/bin/python -B -u -m native_kv_alignment_followup.learning_review "$@"
