#!/bin/bash
#SBATCH --job-name=cosmos-early-native-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_reapproach/early-return-archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base = Path('alignment/research_week_20261204/grasp_reapproach').resolve()
root = base / 'early_native_return'
lock = sha(root / 'lock.json')
result = read(root / 'verified.json')
assert result['lock'] == lock and result['diagnostic_only'] and result['plus_training_inputs'] == 0
assert len(result['rows']) == len({row['case'] for row in result['rows']}) == 16
files = {}
for row in result['rows']:
    marker = Path(row['source'])
    receipt = marker.with_name('verified.json')
    proof = read(marker)
    assert proof['lock'] == lock and proof['receipt'] == sha(receipt)
    record = read(receipt)
    assert record['case'] == row['case'] and record['success'] == row['early']
    for item, digest in record['assets'].items():
        if Path(item).suffix == '.npy':
            path = receipt.with_name(item)
            assert path.is_relative_to(root) and sha(path) == digest
            files[str(path)] = digest
assert len(files) >= 32
publish(base, files, 'early_native_return_dec07', 'early_native_return/shared_receipt.json',
        reserved_bytes=512_000_000)
PY
