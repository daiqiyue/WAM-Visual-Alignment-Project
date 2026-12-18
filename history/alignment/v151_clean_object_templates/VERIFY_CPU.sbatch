#!/bin/bash
#SBATCH --job-name=v151-clean-object-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v151_clean_object_templates/verify-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
exec python3 -B -m v151_clean_object_templates.verify "$1"
