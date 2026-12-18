#!/bin/bash
#SBATCH --job-name=cosmos-static-background-admission
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v391_static_key_attention/background-admission-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
workspace=alignment/v391_static_key_attention
python3 -B - "$workspace" "$1" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

base = Path(sys.argv[1]); audit_job = sys.argv[2]
receipt = json.loads((base / 'verified.json').read_bytes())
if receipt['selected']:
    subprocess.run(['phase1/envs/models/bin/python', '-B', '-m',
                    'v391_static_key_attention.background_probe', 'freeze'], check=True)
    cmd = ['sbatch', '--parsable', str(base / 'BACKGROUND_GPU.sbatch'), audit_job]
    job = subprocess.check_output(cmd, text=True).strip().split(';')[0]
    assert job.isdecimal()
    record = dict(status='submitted', job=job, selected=receipt['selected'])
else:
    record = dict(status='not run', reason='No static-key setting passed clean validation')
with (base / 'background_dispatch.json').open('x') as out:
    json.dump(record, out, indent=2)
print(record, flush=True)
PY
