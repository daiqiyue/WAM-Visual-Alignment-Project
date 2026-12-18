#!/bin/bash
#SBATCH --job-name=cosmos-gripper-clean-pair-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:25:00
#SBATCH --output=alignment/v462_gripper_only_retrieval/paired-cpu-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u -m v462_gripper_only_retrieval.evaluate audit matched_gripper 0 "$1" "$2"
phase1/envs/models/bin/python -B -u -m v462_gripper_only_retrieval.evaluate audit shifted_gripper 0 "$1" "$3"
exec phase1/envs/models/bin/python -B -u -m v462_gripper_only_retrieval.compare clean
