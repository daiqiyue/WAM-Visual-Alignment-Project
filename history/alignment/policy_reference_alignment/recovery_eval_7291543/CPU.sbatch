#!/bin/bash
#SBATCH --job-name=cosmos-reference-development-recovery
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=14:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/policy_reference_alignment/recovery_eval_7291543/cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -B -u -m policy_reference_alignment.recovery_eval_7291543.launch dispatch --arm "$1"
