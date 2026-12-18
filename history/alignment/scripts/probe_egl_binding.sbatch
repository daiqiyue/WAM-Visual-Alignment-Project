#!/bin/bash
#SBATCH --job-name=cosmos-EGL-binding-probe
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/evidence/egl-binding-probe-%j.log
set -euo pipefail
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/alignment/scripts"
phase1/envs/models/bin/python -u alignment/scripts/probe_egl_binding.py
