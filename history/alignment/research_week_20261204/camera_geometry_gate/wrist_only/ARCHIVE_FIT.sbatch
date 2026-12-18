#!/bin/bash
#SBATCH --job-name=cosmos-wrist-fit-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/research_week_20261204/camera_geometry_gate/wrist_only/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -Bu - "$1" <<'PY'
import sys
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.camera_geometry_gate.wrist_only.qualify import HERE, LOCK
from research_week_20261204.grasp_handoff.archive import publish

job = str(int(sys.argv[1]))
fit = HERE / f'GPU_{job}'
proof = read(fit / 'verified.json')
assert proof['job'] == job and proof['lock'] == sha(LOCK) and proof['plus_inputs'] == 0
files = proof['sources']
assert {fit / 'models.json', fit / 'clean_validation.json'} == {Path(source) for source in files}
publish(HERE, files, f'camera_wrist_clean_{job}', f'shared_fit_{job}.json', reserved_bytes=512_000_000)
PY
