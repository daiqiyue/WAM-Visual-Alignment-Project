#!/bin/bash
#SBATCH --job-name=cosmos-texture-router-dispatch
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v398_texture_rank_routing/development-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v398_texture_rank_routing.development verify "$1"
exec phase1/envs/models/bin/python -B -u -m v398_texture_rank_routing.development dispatch "$1"
