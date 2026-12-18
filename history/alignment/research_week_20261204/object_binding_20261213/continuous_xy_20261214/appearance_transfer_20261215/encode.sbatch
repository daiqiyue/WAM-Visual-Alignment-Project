#!/bin/bash
#SBATCH --job-name=ap-encode
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=42G
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/encode-%A_%a-%j.log
set -euo pipefail
base=alignment/research_week_20261204/object_binding_20261213
v=/path/to/reports/cosmos_contact_deadline_recovery_20261214
t=/path/to/shared/assets/cosmos_visual_alignment/object_binding_dec13/preopening_control_dec14
export PYTHONPATH="$PWD/$base/preopening_control:$PWD/$base/contact_deadline:$PWD/$base/learned_handoff:$PWD/$base/pose_matched:$v:$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
a="$v/decision_authority"
export PYTHONPATH="$a/after_release:$a:$PYTHONPATH"
export PYTHONPATH="$a/earlier_packet:$PYTHONPATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ulimit -c 0
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
umask 077
export HOME=$(mktemp -d)
export XDG_CACHE_HOME="$HOME" TMPDIR="$HOME" TEMP="$HOME"
export __GL_THREADED_OPTIMIZATIONS=0 __GL_SHADER_DISK_CACHE=0
export PYTHONPATH="$a/current_contact:$a/receiver_alignment:$PYTHONPATH"
phase1/envs/models/bin/python -Bu "/path/to/Conv_AI/alignment/research_week_20261204/object_binding_20261213/continuous_xy_20261214/appearance_transfer_20261215/encode.py" "$@"
