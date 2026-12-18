#!/bin/bash
#SBATCH --job-name=v209-temporal-foreground-fit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:25:00
#SBATCH --output=alignment/v209_temporal_foreground_correspondence/fit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
exec phase1/envs/models/bin/python -B -u -m v209_temporal_foreground_correspondence.fit "$1"
