#!/bin/bash
#SBATCH --job-name=cosmos-edge-captured-first-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:35:00
#SBATCH --output=alignment/v475_edge_gated_joint_policy/pair-captured-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v475_edge_gated_joint_policy.background_audit
exec phase1/envs/models/bin/python -B -u -m v475_edge_gated_joint_policy.assessment closedloop
