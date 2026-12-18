#!/bin/bash
#SBATCH --job-name=v102-frozen-teacher-shift
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v102_teacher_visual_shift/GPU-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -u -m v102_teacher_visual_shift.encode
