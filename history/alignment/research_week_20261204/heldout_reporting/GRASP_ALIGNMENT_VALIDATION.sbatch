#!/bin/bash
#SBATCH --job-name=cosmos-clean-grasp-validation
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=5
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/heldout_reporting/grasp-alignment-validation-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
out="$PWD/alignment/research_week_20261204/heldout_reporting/grasp_alignment_validation_CPU_$SLURM_JOB_ID"
mkdir "$out"
export out python_bin="$PWD/phase1/envs/models/bin/python" module=research_week_20261204.heldout_reporting.grasp_alignment_validation
seq 0 4 | xargs -n 1 -P "$SLURM_CPUS_PER_TASK" bash -c \
    '"$python_bin" -Bu -m "$module" run --shard "$1" --root "$out" > "$out/part-$1.log" 2>&1' _
"$python_bin" -Bu -m "$module" report --root "$out"
