#!/bin/bash
#SBATCH --job-name=cosmos-clean-target-action-info
#SBATCH --partition=ice-cpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:12:00
#SBATCH --output=alignment/research_week_20261204/clean_action_information/slurm-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
phase1/envs/models/bin/python -B -u alignment/research_week_20261204/clean_action_information/probe.py
