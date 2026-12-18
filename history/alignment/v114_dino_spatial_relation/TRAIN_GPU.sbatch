#!/bin/bash
#SBATCH --job-name=v114-DINO-native-spatial20000
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --constraint=platinum8462y+
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --exclude=compute-node,compute-node
#SBATCH --no-requeue
#SBATCH --output=alignment/v114_dino_spatial_relation/train-%j.log
set -euo pipefail
ulimit -c 0
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
phase1/envs/models/bin/python -c 'from v107_action_key_main.common import assert_training_allowed; assert_training_allowed()'
phase1/envs/models/bin/python -c 'from v114_dino_spatial_relation.production import checked_plan; checked_plan()'
phase1/envs/models/bin/python -c 'import torch; assert float(torch.ones(32,device="cuda").sum())==32'
cleanup_staging() {
python3 - <<'PY'
import json,os,shutil
from pathlib import Path
p=Path('/tmp')/f"researcher_cosmos_{os.environ['SLURM_JOB_ID']}"
proof=p/'robot/verified_C0.json'
if proof.exists() and json.loads(proof.read_text())['job_id']==os.environ['SLURM_JOB_ID']:
    shutil.rmtree(p)
PY
}
trap cleanup_staging EXIT
phase1/envs/models/bin/python -u -m v6.stage
export DIT4DIT_ROBOT_DIR="/tmp/researcher_cosmos_${SLURM_JOB_ID}/robot"
phase1/envs/models/bin/python -B -u -m v114_dino_spatial_relation.train "$@"
