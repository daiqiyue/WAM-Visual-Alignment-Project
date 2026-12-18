#!/bin/bash
#SBATCH --job-name=cosmos-executed-motion-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/motion_direct_physics/report-%j.log
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -B -m research_week_20261204.motion_direct_physics.report "$@"
