#!/bin/bash
#SBATCH --job-name=cosmos-routed-state-replay
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v500_routed_early_envelope_replay/replay-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable PYTHONUNBUFFERED=1
exec phase1/envs/models/bin/python -B -u -m v500_routed_early_envelope_replay.replay run "$SLURM_ARRAY_TASK_ID"
