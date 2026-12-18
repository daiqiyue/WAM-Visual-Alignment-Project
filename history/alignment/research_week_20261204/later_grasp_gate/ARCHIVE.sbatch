#!/bin/bash
#SBATCH --job-name=cosmos-later-grasp-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/later_grasp_gate/archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path
from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

home = Path('alignment/research_week_20261204/later_grasp_gate').resolve()
report = home/'direct_verified.json'
lock = home/'direct_lock.json'
summary = read(report)
assert summary['lock'] == sha(lock) and len(summary['rows']) == 320 and summary['plus_training_inputs'] == 0
paths = (report, lock, home/'calibration.json', home/'verified.json', home/'shadow_verified.json')
files = {str(p):sha(p) for p in paths}
new = [r for r in summary['rows'] if r['new_direct_receipt']]
assert len(new) == len(read(lock)['cases']) == summary['new_rollouts'] == 4
for row in new:
    path = Path(row['new_direct_receipt'])
    proof = read(path)
    rollout = path.with_name('verified.json')
    evidence = read(rollout)
    assert proof['receipt'] == sha(rollout) and proof['case'] == evidence['case'] == row['case']
    assert proof['success'] == evidence['success'] == bool(row['later_grasp'])
    files.update({str(p):sha(p) for p in (path,rollout)})
    for name,value in evidence['assets'].items():
        asset = rollout.with_name(name)
        assert sha(asset) == value
        files[str(asset)] = value
publish(home,files,'later_grasp_dec07','shared_receipt.json',reserved_bytes=560_000_000)
PY
