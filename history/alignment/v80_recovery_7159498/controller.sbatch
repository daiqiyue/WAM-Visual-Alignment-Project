#!/bin/bash
#SBATCH --job-name=v80-recovered-evaluation-only
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=18:00:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v80_recovery_7159498/controller-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 - <<'PY'
import hashlib,json,pathlib
b=pathlib.Path('alignment/v80_recovery_7159498');p=json.loads((b/'recovery_plan.json').read_text())
assert p['identity_sha256']==hashlib.sha256(json.dumps({k:v for k,v in p.items() if k!='identity_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()
for f,h in p['sources'].items():assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()==h,f
unit=json.loads((b/'CPU_fixture_verified.json').read_text());assert unit['status']=='completed_CPU_fixture_only'
assert unit['wrapper_source_sha256']==p['sources'][str(b/'evaluate_capture.py')]
PY
python3 -u -m v80_recovery_7159498.drive
