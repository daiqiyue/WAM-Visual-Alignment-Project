#!/bin/bash
#SBATCH --job-name=cosmos-contact-anchor-smoke
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/object_binding_20261213/contact_deadline/anchor-%j.log
set -eu
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
phase1/envs/models/bin/python -Bu alignment/research_week_20261204/object_binding_20261213/contact_deadline/anchor_replay.py
