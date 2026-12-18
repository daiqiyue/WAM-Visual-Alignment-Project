#!/bin/bash
#SBATCH --job-name=cosmos-wrist-variant-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/research_week_20261204/camera_geometry_gate/wrist_only/archive-variant-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
phase1/envs/models/bin/python -Bu - "$1" "$2" <<'PY'
import sys
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.camera_geometry_gate.wrist_only import distillation, width
from research_week_20261204.grasp_handoff.archive import publish

kind, job = sys.argv[1], str(int(sys.argv[2]))
variant = {'distill': distillation, 'width': width}[kind]
fit = variant.HERE / f'{kind}_GPU_{job}'
proof = read(fit / 'verified.json')
assert proof['job'] == job and proof['lock'] == sha(variant.LOCK) and proof['plus_inputs'] == 0
files = proof['sources']
assert {fit / 'models.json', fit / 'clean_validation.json'} == {Path(name) for name in files}
publish(variant.HERE, files, f'camera_wrist_{kind}_{job}', f'shared_{kind}_{job}.json', reserved_bytes=512_000_000)
PY
