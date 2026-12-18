#!/bin/bash
#SBATCH --job-name=cosmos-two-view-action-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:18:00
#SBATCH --output=alignment/v472_joint_geometric_readout/check-%j.log
set -euo pipefail
root=alignment/v472_joint_geometric_readout
bash "$root/CPU.sbatch" "$1" "$2"
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v472_joint_geometric_readout.compare
