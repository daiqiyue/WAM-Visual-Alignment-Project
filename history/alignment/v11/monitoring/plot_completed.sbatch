#!/bin/bash
#SBATCH --job-name=v11-CPU-completed-loss-curves
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v11/evidence/complete-curves-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 - <<'PY'
import json
from pathlib import Path
from v11.launch import gate
plan=gate('full')
out=Path('alignment/v11/outputs')/plan['labels']['full']/'teacher_anchored/seed0'
status=json.loads((out/'status.json').read_text())
assert status['status']=='completed' and status['updates_completed']==2000
PY
phase1/envs/models/bin/python -u -m v11.evaluation.learning
