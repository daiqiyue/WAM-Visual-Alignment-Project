#!/bin/bash
#SBATCH --job-name=clean-surface-rays-full
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --array=0-9%5
#SBATCH --no-requeue
#SBATCH --output=alignment/v242_grip_surface_orientation/full/rays-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable PYTHONUNBUFFERED=1
exec phase1/envs/models/bin/python -B -u -m v242_grip_surface_orientation.full replay "$SLURM_ARRAY_TASK_ID"
