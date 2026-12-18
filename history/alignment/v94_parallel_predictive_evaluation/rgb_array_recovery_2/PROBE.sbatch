#!/bin/bash
#SBATCH --job-name=v94-RGB-device-reproduction
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:2
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --nodelist=compute-node
#SBATCH --no-requeue
#SBATCH --output=alignment/v94_parallel_predictive_evaluation/rgb_array_recovery_2/PROBE-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
phase1/envs/models/bin/python -u -m v94_parallel_predictive_evaluation.rgb_array_recovery_2.probe
