#!/bin/bash
#SBATCH --job-name=v152-clean-temporal-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v152_clean_temporal_localization/verify-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
exec python3 -B -u -m v152_clean_temporal_localization.verify "$1"
