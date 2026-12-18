#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-canonical-render-hardware
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:08:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v299_render_hardware_probe/probe-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
exec phase1/envs/models/bin/python -B -u -m v299_render_hardware_probe.probe
