#!/bin/bash
#SBATCH --job-name=v76-fit-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v76_bridge_fit_h200/verify-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
phase1/envs/models/bin/python -u -m v76_bridge_fit_h200.verify
