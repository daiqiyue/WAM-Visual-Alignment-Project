#!/bin/bash
#SBATCH --job-name=cosmos-preclosure-relative
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:14:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/preclosure_relative/clean-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu -m research_week_20261204.preclosure_relative.calibrate freeze
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.preclosure_relative.calibrate fit
