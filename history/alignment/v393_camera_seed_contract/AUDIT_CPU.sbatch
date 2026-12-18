#!/bin/bash
#SBATCH --job-name=cosmos-progressive-video-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v393_camera_seed_contract/audit-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec phase1/envs/models/bin/python -B -u -m v393_camera_seed_contract.audit "$1" \
    "alignment/v393_camera_seed_contract/$1/verified_closedloop_${SLURM_JOB_ID}.json"
