#!/bin/bash
#SBATCH --job-name=cosmos-camera-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/research_week_20261204/camera_geometry_gate/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -Bu -m research_week_20261204.camera_geometry_gate.archive_closedloop
