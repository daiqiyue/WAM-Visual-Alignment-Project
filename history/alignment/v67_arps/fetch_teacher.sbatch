#!/bin/bash
#SBATCH --job-name=v67-fetch-pinned-vjepa2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=alignment/v67_arps/fetch-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -u -m v67_arps.fetch_teacher
