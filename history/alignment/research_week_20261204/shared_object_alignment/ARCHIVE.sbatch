#!/bin/bash
#SBATCH --job-name=cosmos-shared-clean-object-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=pace-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/shared_object_alignment/archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - "$1" <<'PY'
from pathlib import Path
import sys

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base = Path('alignment/research_week_20261204/shared_object_alignment').resolve()
receipt = base/f'CPU_{sys.argv[1]}/verified.json'
proof = read(receipt)
assert proof['lock'] == sha(base/'lock.json') and proof['plus_training_inputs'] == 0
files = {str(receipt):sha(receipt), str(base/'lock.json'):proof['lock']}
for name in ('models','validation'):
    p = receipt.with_name(f'{name}.json')
    assert sha(p) == proof[name]
    files[str(p)] = proof[name]
publish(base,files,'shared_object_alignment_dec07','shared_receipt.json',reserved_bytes=512_000_000)
PY
