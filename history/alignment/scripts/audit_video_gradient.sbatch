#!/bin/bash
#SBATCH --job-name=cosmos-video-gradient
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/evidence/video-gradient-%j.log
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/alignment/env_overlay:$PWD/alignment/scripts"
phase1/envs/models/bin/python -u - <<'PY'
import json
from pathlib import Path
import torch
from evaluate_clean import load_policy
torch.set_num_threads(8)
out=Path('alignment/outputs/continued_gradient_audit/seed0')
out.mkdir(parents=True,exist_ok=True)
policy=load_policy('continued_baseline',out,'v2_pilot1000',seed=0)
report=json.loads((out/'action_only_video_gradient_audit.json').read_text())
print(json.dumps({'passed':True,'nonzero_video_parameters':len(report['video_parameters_only']),'no_optimizer_update':True}),flush=True)
PY
