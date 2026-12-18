#!/bin/bash
#SBATCH --job-name=cosmos-registered-continuation-gate
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:14:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/registered_continuation/gate-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
work=alignment/research_week_20261204/registered_continuation
phase1/envs/models/bin/python -Bu -m research_week_20261204.registered_continuation.experiment smoke
dependencies=
for slot in {1..5}; do
    job=$(sbatch --parsable "$work/RUN.sbatch" "$slot")
    [[ "$job" =~ ^[0-9]+$ ]]
    printf 'slot_%s\t%s\n' "$slot" "$job" >> "$work/jobs.tsv"
    dependencies="$dependencies:$job"
done
report=$(sbatch --parsable --dependency="afterok$dependencies" "$work/REPORT.sbatch")
[[ "$report" =~ ^[0-9]+$ ]]
printf 'report\t%s\n' "$report" >> "$work/jobs.tsv"
