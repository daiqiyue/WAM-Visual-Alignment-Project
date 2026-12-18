#!/bin/bash
#SBATCH --job-name=v25-decay-CPU-control-figures
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v25/decay1x/analysis/control_figures_revision1/jobs/control-figures-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -u -m v25.decay1x.analysis.control_figures_revision1.control_figures
