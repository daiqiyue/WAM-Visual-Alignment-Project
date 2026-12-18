#!/bin/bash
#SBATCH --job-name=cosmos-preclosure-timing
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:16:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/preclosure_reobserve/timing-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.preclosure_reobserve.schedule_review
