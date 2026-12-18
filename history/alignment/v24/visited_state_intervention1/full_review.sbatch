#!/bin/bash
#SBATCH --job-name=v24-visited-state-CPU-full-video
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v24/visited_state_intervention1/jobs/full-video-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -u -m v24.visited_state_intervention1.full_review
