#!/bin/bash
#SBATCH --job-name=cosmos-grasp-location-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/onpolicy_grasp_location/report-%j.log
set -eu
export OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B alignment/research_week_20261204/onpolicy_grasp_location/report.py "$@"
