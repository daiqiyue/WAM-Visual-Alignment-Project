#!/bin/bash
#SBATCH --job-name=cosmos-independent-grasp-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_frame/independent-archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.grasp_frame.independent_archive
