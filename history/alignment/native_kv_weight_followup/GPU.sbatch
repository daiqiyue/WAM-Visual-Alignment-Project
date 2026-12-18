#!/bin/bash
#SBATCH --job-name=cosmos-kv-weight-followup
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --exclude=compute-node
#SBATCH --constraint=platinum8462y+
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --time-min=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/native_kv_weight_followup/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -B -u -m v499_authorized_ice_evaluation.dispatch preflight
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
phase1/envs/models/bin/python -B -u -m native_kv_weight_followup.entry "$1"
