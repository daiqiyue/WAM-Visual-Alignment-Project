#!/bin/bash
#SBATCH --job-name=cosmos-independent-freeze
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/independent_registration/freeze-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
d=alignment/research_week_20261204/independent_registration
phase1/envs/models/bin/python -Bu -m research_week_20261204.independent_registration.run freeze \
    "$d/qualified_GPU_$1/verified.json" "$d/qualified_GPU_$2/verified.json"
