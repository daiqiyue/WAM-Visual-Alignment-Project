#!/bin/bash
#SBATCH --job-name=clean-surface-rays
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:18:00
#SBATCH --array=0,2,4,9
#SBATCH --no-requeue
#SBATCH --output=alignment/v242_grip_surface_orientation/rays-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable
exec phase1/envs/models/bin/python -B -u -m v242_grip_surface_orientation.ray_pilot --task "$SLURM_ARRAY_TASK_ID"
