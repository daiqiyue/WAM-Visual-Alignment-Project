#!/bin/bash
#SBATCH --job-name=v17-CPU-training-components
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v17/monitoring/training_components/plot-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/researcher_v17_training_plot_${SLURM_JOB_ID}"
phase1/envs/models/bin/python -u alignment/v17/monitoring/training_components/plot.py
