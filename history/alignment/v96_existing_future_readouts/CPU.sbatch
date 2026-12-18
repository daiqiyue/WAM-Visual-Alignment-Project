#!/bin/bash
#SBATCH --job-name=v96-saved-readout-comparison
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v96_existing_future_readouts/CPU-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -u -m v96_existing_future_readouts.analyze
