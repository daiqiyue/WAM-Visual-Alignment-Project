#!/bin/bash
#SBATCH --job-name=CPU-raw-current-kinematics
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=alignment/counterfactual_data_audit/evidence/kinematics-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -u -m counterfactual_data_audit.prefetch_candidate
phase1/envs/models/bin/python -u -m counterfactual_data_audit.forward_kinematics
