#!/bin/bash
#SBATCH --job-name=v73-native-coordinators
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=18:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v73_native_evaluation/orchestration_cpu_v1/CPU-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 -u alignment/v73_native_evaluation/orchestration_cpu_v1/supervise.py
