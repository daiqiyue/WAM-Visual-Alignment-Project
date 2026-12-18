#!/bin/bash
#SBATCH --job-name=cosmos-viewpoint-goal-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/residual_goal_readout/viewpoint-report-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.residual_goal_readout.viewpoint_readout report
