#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-target-approach-readonly
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --mem=10G
#SBATCH --cpus-per-task=2
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v243_target_approach/replay-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable PYTHONUNBUFFERED=1
exec phase1/envs/models/bin/python -B -u -m v243_target_approach.replay --task "${SLURM_ARRAY_TASK_ID:-0}" "$@"
