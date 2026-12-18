#!/bin/bash
#SBATCH --job-name=cosmos-final-layout-resume
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/heldout_reporting/layout-resume-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
folder=alignment/research_week_20261204/heldout_reporting
exec 7>"$folder/post_route_layout.guard"
flock -n 7
phase1/envs/models/bin/python -Bu -m research_week_20261204.heldout_reporting.layout_resume
