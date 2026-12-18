#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-clean-contact-labels
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=14G
#SBATCH --array=0-9%10
#SBATCH --time=00:50:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v217_visual_proprio_reliability/contact_observability/replay-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable PYTHONUNBUFFERED=1
exec phase1/envs/models/bin/python -B -u -m v217_visual_proprio_reliability.contact_observability --collect "$SLURM_ARRAY_TASK_ID"
