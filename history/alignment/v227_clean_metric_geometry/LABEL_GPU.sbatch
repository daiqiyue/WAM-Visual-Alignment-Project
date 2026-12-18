#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-v227-depth-labels
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --constraint=L40S
#SBATCH --cpus-per-task=6
#SBATCH --mem=28G
#SBATCH --time=00:50:00
#SBATCH --no-requeue
#SBATCH --array=0-3%4
#SBATCH --output=alignment/v227_clean_metric_geometry/labels-%A_%a.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec phase1/envs/models/bin/python -B -u -m v227_clean_metric_geometry.depth replay
