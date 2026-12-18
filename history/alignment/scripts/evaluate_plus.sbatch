#!/bin/bash
#SBATCH --job-name=cosmos-plus-dev
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=alignment/evidence/plus-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$PWD/alignment/configs/libero_plus"
export PYTHONPATH="$PWD/alignment/vendor/LIBERO-plus:$PWD/alignment/env_overlay${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for mode in "$@"; do
  if [ -n "${RUN_LABEL:-}" ]; then
    phase1/envs/models/bin/python -u alignment/scripts/evaluate_plus.py --mode "$mode" --limit "${PLUS_LIMIT:-3}" --run-label "$RUN_LABEL"
  else
    phase1/envs/models/bin/python -u alignment/scripts/evaluate_plus.py --mode "$mode" --limit "${PLUS_LIMIT:-3}"
  fi
done
