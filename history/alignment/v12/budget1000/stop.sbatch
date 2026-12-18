#!/bin/bash
#SBATCH --job-name=v12-CPU-fixed1000-budget
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v12/budget1000/evidence/stop-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
python3 -u -m v12.budget1000.stop_at_fixed_checkpoint
