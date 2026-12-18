#!/bin/bash
#SBATCH --job-name=cosmos-release-pose-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/placement_pose_retrieval/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/envs/models/bin/python -Bu - "$1" "${2:-clean}" <<'PY'
import sys
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

root = Path('alignment/research_week_20261204/placement_pose_retrieval').resolve()
job = str(int(sys.argv[1]))
kind = sys.argv[2]
assert kind in ('clean', 'expanded', 'terminal')
directory = root / f'{kind}_CPU_{job}'
report = directory / 'verified.json'
receipt = read(report)
files = {str(report): sha(report)}
if kind in ('clean', 'expanded'):
    plan = root / ('lock.json' if kind == 'clean' else 'expanded_lock.json')
    assert receipt['lock'] == sha(plan) and receipt['unique_clean_episodes'] == 70
    for task in range(10):
        path = directory / f'task_{task}' / 'actions.npz'
        files[str(path)] = receipt['sources'][str(path)]
else:
    assert receipt['lock'] == sha(root / 'terminal_lock_v2.json') and receipt['unique_training_episodes'] == 308
    files.update(receipt['sources'])
assert receipt['plus_inputs'] == 0
publish(root, files, f'{kind}_release_pose_{job}', f'shared_{kind}_{job}.json', reserved_bytes=512_000_000)
PY
