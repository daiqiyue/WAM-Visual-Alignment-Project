#!/bin/bash
#SBATCH --job-name=cosmos-joint-kv-grad-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v508_paired_visual_training_path/audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec python3 -B -u -m v508_paired_visual_training_path.audit "$@"
