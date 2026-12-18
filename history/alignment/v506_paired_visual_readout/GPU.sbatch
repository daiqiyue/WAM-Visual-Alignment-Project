#!/bin/bash
#SBATCH --job-name=cosmos-joint-kv-clean-readout
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --constraint=platinum8462y+
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:35:00
#SBATCH --time-min=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v506_paired_visual_readout/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -B -u -m v499_authorized_ice_evaluation.dispatch preflight
source alignment/v143_spatial_grasp_policy/GPU_ENV.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec phase1/envs/models/bin/python -B -u -m v506_paired_visual_readout.probe run
