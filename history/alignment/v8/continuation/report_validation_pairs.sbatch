#!/bin/bash
#SBATCH --job-name=v8-paired-validation
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=alignment/v8/continuation/evidence/paired-validation-%j.log
set -euo pipefail
python3 - <<'PY'
import hashlib
import json
from pathlib import Path
import runpy
b = Path('alignment/v8/continuation')
p = json.loads((b / 'evidence/paired_validation_analysis_plan.json').read_text())
assert hashlib.sha256(Path(p['source']).read_bytes()).hexdigest() == p['source_sha256']
runpy.run_path(p['source'], run_name='__main__')
PY
