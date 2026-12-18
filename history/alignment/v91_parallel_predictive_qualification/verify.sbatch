#!/bin/bash
#SBATCH --job-name=v91-restore16-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v91_parallel_predictive_qualification/verify-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
python3 -u alignment/v91_parallel_predictive_qualification/verify.py
