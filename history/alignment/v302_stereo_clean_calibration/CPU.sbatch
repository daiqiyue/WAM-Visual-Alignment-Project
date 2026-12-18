#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-train-only-stereo-calibration
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/v302_stereo_clean_calibration/calibrate-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
exec phase1/envs/models/bin/python -B -u -m v302_stereo_clean_calibration.calibrate run
