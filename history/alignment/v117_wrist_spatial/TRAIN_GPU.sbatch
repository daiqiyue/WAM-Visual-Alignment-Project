#!/bin/bash
#SBATCH --job-name=v117-wrist-native-20000
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v117_wrist_spatial/train-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -B -c 'from v107_action_key_main.common import assert_training_allowed; from v117_wrist_spatial.production import checked_plan; assert_training_allowed(); checked_plan()'
phase1/envs/models/bin/python -B -c 'import torch; assert torch.cuda.is_available() and float(torch.ones(32,device="cuda").sum())==32'
cleanup_staging() {
python3 - <<'PY'
import json, os, shutil
from pathlib import Path
p = Path('/tmp') / f"researcher_cosmos_{os.environ['SLURM_JOB_ID']}"
proof = p / 'robot/verified_C0.json'
if proof.exists() and json.loads(proof.read_text())['job_id'] == os.environ['SLURM_JOB_ID']:
    shutil.rmtree(p)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -B -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -B -u -m v117_wrist_spatial.train "$@"
