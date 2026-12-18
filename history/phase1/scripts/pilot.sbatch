#!/bin/bash
#SBATCH --job-name=wam-pilot
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=coe-gpu
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:h100:1
#SBATCH --exclude=compute-node,compute-node
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=phase1/evidence/pilot-%j.log
set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export LIBERO_CONFIG_PATH="$PWD/phase1/configs/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
python - <<'PY'
import json
from pathlib import Path
for model in ['lightwam','dit4dit']:
 p=Path('phase1/outputs/smoke')/model
 assert json.loads((p/'run_status.json').read_text())['status']=='completed', f'{model} smoke incomplete'
 m=json.loads((p/'task00_case0/metadata.json').read_text())
 assert m['leakage_check']['passed'], f'{model} leakage control incomplete'
PY
phase1/envs/models/bin/python phase1/scripts/run_diagnostic.py --model lightwam --stage pilot --cases-per-task "${CASES_PER_TASK:-3}"
phase1/envs/models/bin/python phase1/scripts/run_diagnostic.py --model dit4dit --stage pilot --cases-per-task "${CASES_PER_TASK:-3}"
python phase1/scripts/report.py
