#!/bin/bash
#SBATCH --job-name=cosmos-flow-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/visual_flow_correction/archive-%j.log
set -eu
export PYTHONPATH="$PWD/alignment" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
phase1/envs/models/bin/python -Bu -m research_week_20261204.visual_flow_correction.preserve "$@"
