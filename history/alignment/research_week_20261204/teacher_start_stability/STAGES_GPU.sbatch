#!/bin/bash
#SBATCH --job-name=cosmos-teacher-ridge-stages
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
#SBATCH --output=alignment/research_week_20261204/teacher_start_stability/stages-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -B -u -m research_week_20261204.teacher_start_stability.readout_stages
