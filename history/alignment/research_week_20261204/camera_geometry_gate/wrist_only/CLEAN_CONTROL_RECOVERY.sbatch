#!/bin/bash
#SBATCH --job-name=cosmos-wrist-clean-recovery
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/camera_geometry_gate/wrist_only/clean-control-%j.log
set -euo pipefail
node=${SLURMD_NODENAME:-$(hostname -s)}
printf 'Recovery node %s physical GPU %s\n' "$node" "$SLURM_JOB_GPUS"
if [ "$node" = compute-node ] && [ "$SLURM_JOB_GPUS" = 1 ]; then
    echo 'GPU 1 failed the same two-render checksum check twice. Exiting before model or policy work.' >&2
    exit 92
fi
exec bash alignment/research_week_20261204/camera_geometry_gate/wrist_only/CLEAN_CONTROL.sbatch "$1"
