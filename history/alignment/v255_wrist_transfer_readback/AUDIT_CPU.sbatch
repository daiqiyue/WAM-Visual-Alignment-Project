#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-wrist-map-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v255_wrist_transfer_readback/audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
exec phase1/envs/models/bin/python -B -u -m v255_wrist_transfer_readback.measure audit "$@"
