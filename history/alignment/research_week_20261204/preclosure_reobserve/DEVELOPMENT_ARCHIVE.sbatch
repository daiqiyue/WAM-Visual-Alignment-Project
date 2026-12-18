#!/bin/bash
#SBATCH --job-name=cosmos-preclosure-rollout-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/preclosure_reobserve/development-archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

root = Path('alignment/research_week_20261204/preclosure_reobserve').resolve()
score = read(root/'development_verified.json')
assert score['lock']==sha(root/'development_lock.json') and score['plus_training_inputs']==0
source = [trial['source'] for row in score['rows'] for trial in row['arms'].values()
          if trial['source'] is not None]
assert len(source)==score['direct'] and len(score['rows'])==320
archives = sorted({Path(row['archive']) for row in source})
assert all(p.is_relative_to(root) and p.name=='actions.zip' for p in archives)
publish(root,{str(p):sha(p) for p in archives},'preclosure_development_dec07',
        'development_shared_receipt.json',reserved_bytes=512_000_000)
PY
