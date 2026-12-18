#!/bin/bash
#SBATCH --job-name=cosmos-early-receiver-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/research_week_20261204/release_orientation/early-archive-%j.log
set -euo pipefail
cd /path/to/Conv_AI
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -Bu -m research_week_20261204.release_orientation.archive_early "$@"
