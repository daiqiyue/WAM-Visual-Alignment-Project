#!/bin/bash
#SBATCH --job-name=v93-main-CPU-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v93_parallel_predictive_main/verify-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
python3 -u alignment/v93_parallel_predictive_main/verify.py
