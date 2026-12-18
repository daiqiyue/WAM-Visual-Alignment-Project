#!/bin/bash
#SBATCH --job-name=v20-native-validation71-cache
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --output=alignment/v20/retry1/diagnostics/validation71/render-%j.log
set -euo pipefail
ulimit -c 0
export LIBERO_CONFIG_PATH="$PWD/phase1/configs/libero"
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
phase1/envs/models/bin/python -u -m v20.retry1.gpu_health
phase1/envs/models/bin/python -u -m v20.retry1.diagnostics.validation71.cache --phase "$V20_CACHE_PHASE" --shard "${V20_CACHE_SHARD:-0}"
