#!/bin/bash
#SBATCH --job-name=v166-clean-motion-readout-lock
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:12:00
#SBATCH --output=alignment/v166_clean_object_motion_readout/prepare-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
exec phase1/envs/models/bin/python -B -u -m v166_clean_object_motion_readout.probe --prepare
