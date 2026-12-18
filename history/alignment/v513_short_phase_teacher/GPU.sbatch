#!/bin/bash
#SBATCH --job-name=cosmos-vjepa-clean-short-phase
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:18:00
#SBATCH --time-min=00:08:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v513_short_phase_teacher/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec phase1/envs/models/bin/python -B -u -m v513_short_phase_teacher.probe run
