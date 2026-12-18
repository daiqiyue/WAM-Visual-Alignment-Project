#!/bin/bash
#SBATCH --job-name=cosmos-fixed-C0-reference-qualification
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --constraint=platinum8462y+
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node
#SBATCH --no-requeue
#SBATCH --output=alignment/c0_reference_primitive/gpu_check/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -B -u -m v499_authorized_ice_evaluation.dispatch preflight
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
phase1/envs/models/bin/python -B -u alignment/c0_reference_primitive/gpu_check/run.py
