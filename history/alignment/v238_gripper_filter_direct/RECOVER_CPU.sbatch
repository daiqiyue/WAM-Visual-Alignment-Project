#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-gripper-render-recovery
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v238_gripper_filter_direct/recovery-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v238_gripper_filter_direct.recover
