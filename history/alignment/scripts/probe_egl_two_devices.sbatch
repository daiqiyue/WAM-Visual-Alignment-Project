#!/bin/bash
#SBATCH --job-name=cosmos-EGL-two-devices
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:2
#SBATCH --exclude=compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/evidence/egl-two-devices-%j.log
set -euo pipefail
ulimit -c 0
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/alignment/scripts"
phase1/envs/models/bin/python -u alignment/scripts/probe_egl_two_devices.py
