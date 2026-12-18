#!/bin/bash
#SBATCH --job-name=v64-verify-real16
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/v64/verify-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
phase1/envs/models/bin/python -u -m v64.verify
