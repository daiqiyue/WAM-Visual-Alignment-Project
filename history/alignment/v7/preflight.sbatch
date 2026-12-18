#!/bin/bash
#SBATCH --job-name=v7-entry-preflight
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v7/evidence/preflight-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
phase1/envs/models/bin/python - <<'PY'
import json
from pathlib import Path
import v7.evaluate
import v7.analyze_control
Path('alignment/v7/evidence/entry_preflight.json').write_text(json.dumps(dict(CPU_import_passed=True,GPU_compute=False))+'\n')
print('Evaluation and report CPU imports passed; no GPU computation.')
PY
