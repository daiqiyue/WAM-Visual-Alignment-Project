#!/bin/bash
#SBATCH --job-name=v8-entry-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=alignment/v8/evidence/entry-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1
phase1/envs/models/bin/python - <<'CHECK'
import json
from pathlib import Path
import v8.pilot,v8.evaluate,v8.analyze_control
Path('alignment/v8/evidence/entry_preflight.json').write_text(json.dumps(dict(passed=True,modules=['v8.pilot','v8.evaluate','v8.analyze_control'],model_construction=False,CUDA_execution=False),indent=2)+'\n')
print('entry imports passed without constructing a model')
CHECK
