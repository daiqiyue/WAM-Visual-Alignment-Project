#!/bin/bash
#SBATCH --job-name=cosmos-handoff-evidence-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/residual_goal_readout/handoff-evidence-archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

week = Path('alignment/research_week_20261204').resolve()
home = week/'residual_goal_readout'
clean = home/'evidence_agreement_CPU_7610264'/'verified.json'
viewpoint = home/'viewpoint_readout_verified.json'
contact = week/'later_grasp_gate'/'timing_CPU_7610150'/'verified.json'
checks = [read(p) for p in (clean,viewpoint,contact)]
assert all(r['plus_training_inputs'] == 0 for r in checks)
assert checks[0]['lock'] == sha(home/'evidence_agreement_lock.json')
assert checks[1]['lock'] == sha(home/'viewpoint_readout_lock.json')
assert len(checks[1]['rows']) == 8 and len(checks[2]['rows']) == 4
files = {str(p):sha(p) for p in (clean,viewpoint,contact,home/'evidence_agreement_lock.json',
         home/'viewpoint_readout_lock.json',home/'evidence_agreement_protocol.md',home/'viewpoint_readout_protocol.md')}
for item in checks[0]['models']:
    assert sha(Path(item['path'])) == item['sha256']
    files[item['path']] = item['sha256']
predictions = clean.with_name('clean_validation_predictions.json')
assert sha(predictions) == checks[0]['predictions_sha256']
files[str(predictions)] = checks[0]['predictions_sha256']
files.update(checks[1]['sources'])
publish(week,files,'dec07_handoff_readout_evidence','handoff_readout_archive_receipt.json',reserved_bytes=560_000_000)
PY
