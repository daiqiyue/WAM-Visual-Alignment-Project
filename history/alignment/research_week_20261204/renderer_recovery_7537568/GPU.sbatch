#!/bin/bash
#SBATCH --job-name=cosmos-clean-mean20k-development
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=alignment/teacher_mean_alignment/eval-%j.log
set -euo pipefail
source alignment/research_week_20261204/renderer_recovery_7537568/renderer_env.sh
PYTHONPATH="$PWD/alignment/env_overlay" phase1/envs/models/bin/python -B alignment/research_week_20261204/renderer_recovery_7537568/probe.py
exec bash alignment/teacher_mean_alignment/EVAL_GPU.sbatch "$@"
