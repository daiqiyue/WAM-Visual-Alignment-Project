#!/bin/bash
#SBATCH --job-name=cosmos-clean-trajectory-fit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/v425_clean_trajectory_switch/fit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/phase1"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v425_clean_trajectory_switch.gate
