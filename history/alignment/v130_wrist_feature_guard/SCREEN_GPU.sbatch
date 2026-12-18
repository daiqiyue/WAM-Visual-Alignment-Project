#!/bin/bash
#SBATCH --job-name=v130-clean-wrist-guard
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --exclude=compute-node,compute-node
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v130_wrist_feature_guard/screen-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -B -c 'import torch; assert torch.cuda.is_available() and float(torch.ones(32,device="cuda").sum())==32'
phase1/envs/models/bin/python -B -c 'from v130_wrist_feature_guard.guard import gpu_self_test; gpu_self_test()'
cleanup_staging() {
python3 - <<'PY'
import json,os,shutil
from pathlib import Path
p = Path('/tmp') / f"researcher_cosmos_{os.environ['SLURM_JOB_ID']}"
proof = p / 'robot/verified_C0.json'
if proof.exists() and json.loads(proof.read_text())['job_id']==os.environ['SLURM_JOB_ID']:
    shutil.rmtree(p)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -B -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -B -u -m v130_wrist_feature_guard.screen
