#!/bin/bash
#SBATCH --job-name=v175-shifted-motion-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/v175_shifted_clean_registration/expanded-audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable
exec phase1/envs/models/bin/python -B -u -m v175_shifted_clean_registration.expanded audit --job "$1"
