#!/bin/bash
#SBATCH --job-name=v198-clean-response-ranking
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=alignment/v198_response_guided_actions/judge-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v198_response_guided_actions.judge "$1" "$2"
