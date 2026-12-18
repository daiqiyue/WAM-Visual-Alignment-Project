#!/bin/bash
#SBATCH --job-name=cosmos-preclosure-development
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:22:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/preclosure_reobserve/development-cpu-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu -m research_week_20261204.preclosure_reobserve.development "$1"
if [[ "$1" == report ]]; then
    d=alignment/research_week_20261204/preclosure_reobserve
    j=$(sbatch --parsable "$d/DEVELOPMENT_ARCHIVE.sbatch")
    printf 'development_archive\t%s\n' "${j%%;*}" | tee -a "$d/jobs.tsv"
fi
