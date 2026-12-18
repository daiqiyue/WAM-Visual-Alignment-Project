#!/bin/bash
#SBATCH --job-name=cosmos-filter-background-replay
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:16:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v389_clean_color_cast/background-replay-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable
if [ "$1" = run ]; then
    set -- "$1" "$SLURM_ARRAY_TASK_ID"
fi
exec phase1/envs/models/bin/python -B -u -m v389_clean_color_cast.background_replay "$@"
