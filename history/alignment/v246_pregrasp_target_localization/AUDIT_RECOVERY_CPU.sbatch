#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-pregrasp-compare-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v246_pregrasp_target_localization/compare-audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
exec phase1/envs/models/bin/python -B -u -m v246_pregrasp_target_localization.recover_and_compare audit "$1"
