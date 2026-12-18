#!/bin/bash
#SBATCH --job-name=cosmos-native-kv-development-dispatch
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_alignment_followup/development-dispatch-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m native_kv_alignment_followup.development
