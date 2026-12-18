#!/bin/bash
#SBATCH --job-name=v144-grasp-choice-verify
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v144_grasp_choice/verify-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u alignment/v144_grasp_choice/verify.py
