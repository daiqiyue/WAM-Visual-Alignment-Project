#!/bin/bash
#SBATCH --job-name=cosmos-causal-approach
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/causal_approach/sequence-%j.log
set -eu
export PYTHONPATH="$PWD/alignment" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
base=alignment/research_week_20261204/causal_approach
out="$base/CPU_$SLURM_JOB_ID"
mkdir "$out"
for t in {0..9}; do
    phase1/envs/models/bin/python -Bu "$base/sequence.py" "$t" "$out"
done
