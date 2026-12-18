#!/bin/bash
#SBATCH --job-name=cosmos-donor-prior-rank
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/donor_transfer_prior/rank-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment"
base="$PWD/alignment/research_week_20261204/donor_transfer_prior"
if [[ "$1" == fit ]]; then
    phase1/envs/models/bin/python -Bu -m research_week_20261204.donor_transfer_prior.rank fit "$base/train_$2" "$base/weights_$SLURM_JOB_ID.json"
else
    phase1/envs/models/bin/python -Bu -m research_week_20261204.donor_transfer_prior.rank evaluate "$base/validation_$2" "$base/weights_$3.json" "$base/clean_$SLURM_JOB_ID"
fi
