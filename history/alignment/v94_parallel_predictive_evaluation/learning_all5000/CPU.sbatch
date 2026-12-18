#!/bin/bash
#SBATCH --job-name=v94-learning-plots
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v94_parallel_predictive_evaluation/learning_all5000/CPU-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1
phase1/envs/models/bin/python -u alignment/v94_parallel_predictive_evaluation/learning_all5000/plot.py
