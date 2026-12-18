#!/bin/bash
#SBATCH --job-name=v88-native-learning
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v88_native_alignment_learning/analyze-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
phase1/envs/models/bin/python -u alignment/v88_native_alignment_learning/analyze.py
