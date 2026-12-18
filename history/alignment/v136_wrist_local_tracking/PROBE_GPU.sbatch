#!/bin/bash
#SBATCH --job-name=v136-wrist-track-readout
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --nodelist=compute-node
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v136_wrist_local_tracking/screen-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -B -c 'import torch; assert torch.cuda.is_available() and float(torch.ones(32, device="cuda").sum()) == 32'
cleanup_staging() {
    python3 - <<'PY'
import json, os, shutil
from pathlib import Path

job = os.environ['SLURM_JOB_ID']
path = Path('/tmp') / f'researcher_cosmos_{job}'
proof = path / 'robot/verified_C0.json'
if proof.exists() and json.loads(proof.read_text())['job_id'] == job:
    shutil.rmtree(path)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -B -u -m v136_wrist_local_tracking.probe --freeze
phase1/envs/models/bin/python -B -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -B -u -m v136_wrist_local_tracking.probe
