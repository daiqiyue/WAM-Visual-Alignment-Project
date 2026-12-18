#!/bin/bash
#SBATCH --job-name=v6-capacity-gate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v6/evidence/gate-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
python3 -u -m v6.pilot_gate
