#!/bin/bash
#SBATCH --job-name=cosmos-true-contact-hand
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/contact_pose_reference/cpu-%j.log
set -eu
export PYTHONPATH="$PWD/alignment" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for task in {0..9}; do
    phase1/envs/models/bin/python -B -u alignment/research_week_20261204/contact_pose_reference/run.py "$task"
done
