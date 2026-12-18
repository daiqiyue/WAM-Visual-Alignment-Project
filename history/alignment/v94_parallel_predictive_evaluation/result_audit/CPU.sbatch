#!/bin/bash
#SBATCH --job-name=v94-result-audit-test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v94_parallel_predictive_evaluation/result_audit/CPU-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u -m v94_parallel_predictive_evaluation.result_audit.test_cpu
