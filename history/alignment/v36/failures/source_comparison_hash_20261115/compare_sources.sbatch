#!/bin/bash
#SBATCH --job-name=v36-source-comparison
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=alignment/v36/logs/source-comparison-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
python3 -u -m v36.compare_semantic_sources
