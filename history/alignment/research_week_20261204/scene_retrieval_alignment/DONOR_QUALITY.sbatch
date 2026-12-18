#!/bin/bash
#SBATCH --job-name=cosmos-donor-quality
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/scene_retrieval_alignment/donor-quality-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MAGICK_HOME="$PWD/alignment/env_overlay/native/root/usr"
export MAGICK_CODER_MODULE_PATH="$MAGICK_HOME/lib64/ImageMagick-6.9.13/modules-Q16/coders"
export MAGICK_CONFIGURE_PATH="$MAGICK_HOME/etc/ImageMagick-6"
out="$PWD/alignment/research_week_20261204/scene_retrieval_alignment/donor_quality_$SLURM_JOB_ID"
phase1/envs/models/bin/python -Bu -m research_week_20261204.scene_retrieval_alignment.donor_quality "$out"
