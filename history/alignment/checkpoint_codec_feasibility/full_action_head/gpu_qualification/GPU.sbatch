#!/bin/bash
#SBATCH --job-name=cosmos-full-head-codec-cold-proof
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --constraint=platinum8462y+
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --exclude=compute-node,compute-node,compute-node,compute-node
#SBATCH --no-requeue
#SBATCH --output=alignment/checkpoint_codec_feasibility/full_action_head/gpu_qualification/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -B -u -m v499_authorized_ice_evaluation.dispatch preflight
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m checkpoint_codec_feasibility.full_action_head.gpu_qualification.check qualify
