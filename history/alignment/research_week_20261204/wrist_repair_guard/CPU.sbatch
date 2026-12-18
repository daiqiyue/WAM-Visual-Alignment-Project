#!/bin/bash
#SBATCH --job-name=cosmos-wrist-guard-readback
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:23:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/wrist_repair_guard/cpu-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu -m research_week_20261204.wrist_repair_guard.compare "$1"
if [[ "$1" == report ]]; then
    d=alignment/research_week_20261204/wrist_repair_guard
    j=$(sbatch --parsable "$d/ARCHIVE.sbatch")
    printf 'archive\t%s\n' "${j%%;*}" | tee -a "$d/jobs.tsv"
fi
