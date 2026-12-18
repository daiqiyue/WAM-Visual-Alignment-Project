#!/bin/bash
#SBATCH --job-name=v89-C0-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v89_parallel_predictive_reader/execution_native_prefix_v2/verify-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
python3 -u alignment/v89_parallel_predictive_reader/verify_gpu_prefix.py
