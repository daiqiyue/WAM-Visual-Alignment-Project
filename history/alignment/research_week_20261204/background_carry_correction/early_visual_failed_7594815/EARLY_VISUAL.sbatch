#!/bin/bash
#SBATCH --job-name=cosmos-early-carry-visual
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=65G
#SBATCH --time=01:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/background_carry_correction/early-visual-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64/ImageMagick-6.9.13/modules-Q16/coders"
phase1/envs/models/bin/python -Bu -m research_week_20261204.background_carry_correction.early_visual run
