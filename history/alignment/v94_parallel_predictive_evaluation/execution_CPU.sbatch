#!/bin/bash
#SBATCH --job-name=v94-execution-CPU
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v94_parallel_predictive_evaluation/execution-CPU-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
python3 -u -m v94_parallel_predictive_evaluation.test_execution_cpu
