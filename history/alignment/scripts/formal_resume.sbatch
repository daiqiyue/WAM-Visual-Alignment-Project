#!/bin/bash
#SBATCH --job-name=cosmos-formal-recovery
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:55:00
#SBATCH --output=alignment/evidence/formal-recovery-%j.log
set -euo pipefail
ulimit -c 0
mode="$1"
seed="$2"
archive="$3"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/alignment/scripts"
phase1/envs/models/bin/python -u -c 'from stage_robot import stage_robot; stage_robot()'
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
export LIBERO_CONFIG_PATH="$PWD/phase1/configs/libero"
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/phase1/vendor/LIBERO"
phase1/envs/models/bin/python -u alignment/scripts/resume_formal_evaluation.py --mode "$mode" --seed "$seed" --suite clean --archive "$archive" --verify-egl-binding
export LIBERO_CONFIG_PATH="$PWD/alignment/configs/libero_plus"
export PYTHONPATH="$PWD/alignment/vendor/LIBERO-plus:$PWD/alignment/env_overlay"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
phase1/envs/models/bin/python -u alignment/scripts/resume_formal_evaluation.py --mode "$mode" --seed "$seed" --suite plus_formal --archive "$archive" --verify-egl-binding
