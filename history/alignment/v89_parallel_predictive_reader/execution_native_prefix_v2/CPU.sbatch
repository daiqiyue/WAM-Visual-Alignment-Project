#!/bin/bash
#SBATCH --job-name=v89-reader-CPU
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v89_parallel_predictive_reader/execution_native_prefix_v2/CPU-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
phase1/envs/models/bin/python -u -m v89_parallel_predictive_reader.test_cpu_prefix
