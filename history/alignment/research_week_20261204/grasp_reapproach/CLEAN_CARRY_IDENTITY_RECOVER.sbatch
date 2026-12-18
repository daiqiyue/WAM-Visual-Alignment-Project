#!/bin/bash
#SBATCH --job-name=cosmos-clean-carry-identity-recover
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_reapproach/carry-identity-recover-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disable
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.grasp_reapproach.clean_carry_identity_recovery "$1"
