#!/bin/bash
#SBATCH --job-name=cosmos-directional-sensor-admission
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v390_directional_camera_attention/sensor-admission-%j.log
set -euo pipefail
python3 -B - "$1" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys

base = Path('alignment/v390_directional_camera_attention')
verified = base / 'verified.json'
receipt = json.loads(verified.read_bytes())
record = dict(clean_audit_job=sys.argv[1], clean_result_sha256=hashlib.sha256(verified.read_bytes()).hexdigest())
assert receipt['no_plus_inputs'] and receipt['no_model_updates']
if receipt['selected']:
    args = ['sbatch', '--parsable', str(base / 'SENSOR_GPU.sbatch'), sys.argv[1]]
    job = subprocess.check_output(args, text=True).strip().split(';')[0]
    assert job.isdecimal()
    record.update(status='submitted', diagnostic_job=job, selected=receipt['selected'])
else:
    record.update(status='not run', reason='No setting passed the clean-only accuracy threshold')
with (base / 'sensor_dispatch.json').open('x') as file:
    json.dump(record, file, indent=2)
print(record, flush=True)
PY
