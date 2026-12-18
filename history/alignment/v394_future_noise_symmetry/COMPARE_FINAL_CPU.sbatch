#!/bin/bash
#SBATCH --job-name=cosmos-future-pair-final-compare
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v394_future_noise_symmetry/final-compare-%j.log
set -euo pipefail
base=alignment/v394_future_noise_symmetry
test -s "$base/full_seed_audit.json"
exec phase1/envs/models/bin/python -B -u "$base/compare_development.py" --require-complete \
    "$base/paired_full_development_${SLURM_JOB_ID}.json" \
    "$base/development/antithetic_future_flow/independent_full_actual_seeds.json" \
    "$base/development/independent_future_flow/independent_full_actual_seeds.json"
