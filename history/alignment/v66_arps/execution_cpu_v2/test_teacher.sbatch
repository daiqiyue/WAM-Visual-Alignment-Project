#!/bin/bash
#SBATCH --job-name=v66-teacher-contract
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/v66_arps/execution_cpu_v2/teacher-test-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/phase1/vendor/DiT4DiT:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
phase1/envs/models/bin/python -u -m v66_arps.execution_cpu_v2.test_teacher_contract
