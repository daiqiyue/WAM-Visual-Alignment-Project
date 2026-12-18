#!/bin/bash
#SBATCH --job-name=v70-readout-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/v70_native_alignment/recovery_det_v1/controller-%j.log
set -euo pipefail
python -u -m alignment.v70_native_alignment.recovery_det_v1.controller
