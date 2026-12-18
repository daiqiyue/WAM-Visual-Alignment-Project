#!/bin/bash
#SBATCH --job-name=cosmos-native-kv-gradient-review
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_alignment_followup/gradient-review-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -u -m native_kv_alignment_followup.gradient_review "$1"
