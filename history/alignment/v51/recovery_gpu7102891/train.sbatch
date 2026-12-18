#!/bin/bash
#SBATCH --job-name=v51-dinov3-fulltrain
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v51/recovery_gpu7102891/main-train-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cleanup_staging() {
    python3 - <<'PY'
import json, os, shutil
from pathlib import Path
directory = Path('/tmp') / f"researcher_cosmos_{os.environ['SLURM_JOB_ID']}"
proof = directory / 'robot/verified_C0.json'
if proof.exists() and json.loads(proof.read_text())['job_id'] == os.environ['SLURM_JOB_ID']:
    shutil.rmtree(directory)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -u -m v51.recovery_gpu7102891.gpu_probe
phase1/envs/models/bin/python -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -u -m v51.recovery_gpu7102891.entry train "$@"
