#!/bin/bash
#SBATCH --job-name=cosmos-shared-clean-object-fit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=pace-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:22:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/shared_object_alignment/fit-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
out="$PWD/alignment/research_week_20261204/shared_object_alignment/CPU_$SLURM_JOB_ID"
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.shared_object_alignment.fit run "$out"
