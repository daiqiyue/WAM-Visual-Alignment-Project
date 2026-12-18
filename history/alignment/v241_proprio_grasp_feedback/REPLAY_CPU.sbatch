#!/bin/bash
#SBATCH --job-name=clean-grasp-feedback
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=14G
#SBATCH --array=0-9%5
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v241_proprio_grasp_feedback/replay-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable PYTHONUNBUFFERED=1
exec phase1/envs/models/bin/python -B -u -m v241_proprio_grasp_feedback.measure replay "$SLURM_ARRAY_TASK_ID"
