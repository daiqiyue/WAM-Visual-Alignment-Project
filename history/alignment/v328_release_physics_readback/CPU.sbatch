#!/bin/bash
#SBATCH --job-name=v217-visual-proprio-check-release-physics
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v328_release_physics_readback/cpu-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ "$1" = run ]; then
    exec phase1/envs/models/bin/python -B -u -m v328_release_physics_readback.replay run "$SLURM_ARRAY_TASK_ID"
fi
exec phase1/envs/models/bin/python -B -u -m v328_release_physics_readback.replay audit "$2"
