#!/bin/bash
#SBATCH --job-name=cosmos-landmark-camera-reservation
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=9G
#SBATCH --time=00:50:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/camera_geometry_gate/landmark-camera-reservation-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu -m research_week_20261204.camera_geometry_gate.landmark_camera_reservation
