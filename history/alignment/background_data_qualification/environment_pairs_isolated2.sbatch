#!/bin/bash
#SBATCH --job-name=background-env-pairs-isolated2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-9%2
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node
#SBATCH --output=alignment/background_data_qualification/evidence/environment-pairs-isolated2-%A_%a.log
set -euo pipefail
ulimit -c 0
export LIBERO_CONFIG_PATH="$PWD/phase1/configs/libero"
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$PWD/alignment/env_overlay/native/root/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 -u -m background_data_qualification.environment_pairs_isolated2 --check-only
phase1/envs/models/bin/python -u -m background_data_qualification.environment_pairs_isolated2 --task-id "$SLURM_ARRAY_TASK_ID"
