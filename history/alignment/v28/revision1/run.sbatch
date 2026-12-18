#!/bin/bash
#SBATCH --job-name=v28-CPU-phase-replay
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v28/revision1/jobs/replay-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Import a window backend, but create neither window nor offscreen context.
export MUJOCO_GL=glx PYOPENGL_PLATFORM=glx
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$PWD/alignment/env_overlay/native/root/etc/ImageMagick-6"
args=()
if [[ "$V28_PHASE" == qualification ]]; then args+=(--qualification); else args+=(--setting "$V28_SETTING"); fi
phase1/envs/models/bin/python -u -m v28.revision1.launch "${args[@]}"
