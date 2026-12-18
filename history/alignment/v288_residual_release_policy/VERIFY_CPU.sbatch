#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-residual-release-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v288_residual_release_policy/verify-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for step in 4 750 2500 5000; do
  if [[ -f alignment/v288_residual_release_policy/production/verified_$((10000+step)).json ]]; then
    continue
  fi
  phase1/envs/models/bin/python -B -u -m v288_residual_release_policy.verify "$step"
done
