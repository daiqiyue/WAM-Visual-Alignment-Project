#!/bin/bash
#SBATCH --job-name=cosmos-clean-pinch-vision
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_frame/visual-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
dest="$PWD/alignment/research_week_20261204/grasp_frame/visual_GPU_$1"
mkdir -p "$dest"
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.grasp_frame.visual extract --root "$dest" --shard "$2"
