#!/bin/bash
#SBATCH --job-name=cosmos-existing-endpoint-parameters
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_weight_followup/parameter_readback/cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u alignment/native_kv_weight_followup/parameter_readback/analyze.py run
