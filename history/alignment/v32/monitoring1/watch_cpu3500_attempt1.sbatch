#!/bin/bash
#SBATCH --job-name=v32-CPU-observe3500
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:55:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v32/monitoring1/jobs/observer3500-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
python3 -u -m v32.monitoring1.watch_cpu3500_attempt1 --step 3500 --seconds 3000
