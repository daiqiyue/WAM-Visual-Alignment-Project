#!/bin/bash
#SBATCH --job-name=v80-evaluation-resources16
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=18:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v80_eval_resources_v2/CPU-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 - <<'PY'
import hashlib,json,pathlib
base=pathlib.Path('alignment/v80_eval_resources_v2')
p=json.loads((base/'execution_override.json').read_text())
assert p['identity_sha256']==hashlib.sha256(json.dumps({k:v for k,v in p.items() if k!='identity_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert hashlib.sha256((base/'drive.py').read_bytes()).hexdigest()==p['new_driver_sha256']
assert hashlib.sha256(pathlib.Path('alignment/v80_native7500_evaluation/drive.py').read_bytes()).hexdigest()==p['old_driver_sha256']
assert p['new_training_submissions']==0 and p['new_parallel_GPU_jobs']==16
PY
python3 -u alignment/v80_eval_resources_v2/drive.py
