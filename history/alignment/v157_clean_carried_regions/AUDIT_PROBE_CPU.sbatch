#!/bin/bash
#SBATCH --job-name=v157-clean-grasp-readout-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v157_clean_carried_regions/probe-audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable
exec phase1/envs/models/bin/python -B -u -m v157_clean_carried_regions.audit_probe "$1"
