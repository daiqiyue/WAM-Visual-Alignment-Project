#!/bin/bash
#SBATCH --job-name=cosmos-full-head-codec-CPU
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/checkpoint_codec_feasibility/full_action_head/cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m checkpoint_codec_feasibility.full_action_head.benchmark
