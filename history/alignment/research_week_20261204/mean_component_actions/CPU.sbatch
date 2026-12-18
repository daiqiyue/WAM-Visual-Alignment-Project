#!/bin/bash
#SBATCH --job-name=cosmos-mean-components-test
#SBATCH --partition=ice-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:12:00
#SBATCH --output=alignment/research_week_20261204/mean_component_actions/cpu-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -B -u -m research_week_20261204.mean_component_actions.check
