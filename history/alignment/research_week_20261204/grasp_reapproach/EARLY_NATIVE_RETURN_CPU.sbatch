#!/bin/bash
#SBATCH --job-name=cosmos-early-native-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_reapproach/early-return-report-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu -m research_week_20261204.grasp_reapproach.early_native_return "$1"
