#!/bin/bash
#SBATCH --job-name=v39-teacher-change-CPU
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=alignment/v39/logs/teacher-change-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase1/envs/models/bin/python -u -m v39.measure_teacher_change
