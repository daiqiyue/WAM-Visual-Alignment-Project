#!/bin/bash
#SBATCH --job-name=paired-head-completed-review
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/paired_head_comparison_20261115/analysis-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# The locked analyzer refuses incomplete proof files and verifies source hashes.
# Dependencies include the original observer and its already scheduled successor.
phase1/envs/models/bin/python -u -m paired_head_comparison_20261115.analyze
