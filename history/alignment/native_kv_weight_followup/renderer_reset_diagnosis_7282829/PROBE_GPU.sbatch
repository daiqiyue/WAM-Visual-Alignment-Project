#!/bin/bash
#SBATCH --job-name=cosmos-canonical-reset-diagnostic
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --constraint=platinum8462y+
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --exclude=compute-node,compute-node,compute-node
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_weight_followup/renderer_reset_diagnosis_7282829/probe-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
phase1/envs/models/bin/python -B -u -m v499_authorized_ice_evaluation.dispatch preflight
phase1/envs/models/bin/python -B -c 'import torch; assert torch.cuda.is_available() and float(torch.ones(32, device="cuda").sum()) == 32'
phase1/envs/models/bin/python -B -u -m native_kv_weight_followup.renderer_reset_diagnosis_7282829.probe --label a
phase1/envs/models/bin/python -B -u -m native_kv_weight_followup.renderer_reset_diagnosis_7282829.probe --label b
PYTHONHASHSEED=0 phase1/envs/models/bin/python -B -u -m native_kv_weight_followup.renderer_reset_diagnosis_7282829.probe --label c
PYTHONHASHSEED=0 phase1/envs/models/bin/python -B -u -m native_kv_weight_followup.renderer_reset_diagnosis_7282829.probe --label d
