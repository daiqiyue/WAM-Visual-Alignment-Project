#!/bin/bash
#SBATCH --job-name=cosmos-joint-target-bg-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v511_joint_target_background_transfer/audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python3 -B -u -m v511_joint_target_background_transfer.probe audit "$@"
