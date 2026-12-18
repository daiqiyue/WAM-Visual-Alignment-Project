#!/bin/bash
#SBATCH --job-name=cosmos-clean10
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=alignment/evidence/clean-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$PWD/phase1/configs/libero"
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/phase1/vendor/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for mode in "$@"; do
  if [ -n "${RUN_LABEL:-}" ]; then
    phase1/envs/models/bin/python -u alignment/scripts/evaluate_clean.py --mode "$mode" --run-label "$RUN_LABEL"
  else
    phase1/envs/models/bin/python -u alignment/scripts/evaluate_clean.py --mode "$mode"
  fi
done
