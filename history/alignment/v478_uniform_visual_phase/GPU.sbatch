#!/bin/bash
#SBATCH --job-name=cosmos-uniform-clean-vision
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:24:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v478_uniform_visual_phase/gpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
exec phase1/envs/models/bin/python -B -u -m v478_uniform_visual_phase.probe run "$1"
