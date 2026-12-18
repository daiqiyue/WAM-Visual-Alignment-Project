#!/bin/bash
#SBATCH --job-name=cosmos-temporal-landmark-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=pace-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/landmark_temporal_memory/archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - "$1" "$2" <<'PY'
from pathlib import Path
import sys

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base = Path('alignment/research_week_20261204').resolve()
memory = base/f'landmark_temporal_memory/CPU_{sys.argv[1]}'
result = read(memory/'verified.json')
assert result['plus_training_inputs'] == result['new_policy_rollouts'] == 0
assert sha(memory/'weight.json') == result['model_sha256']
assert sha(memory/'validation.json') == result['validation_sha256']
gate = base/'first_grasp_gate'
physical = gate/f'physical_CPU_{sys.argv[2]}/verified.json'
assert read(physical)['source'] == sha(gate/'direct_verified.json')
coverage = gate/'residual_coverage.json'
assert read(coverage)['sources'][str(gate/'direct_verified.json')] == sha(gate/'direct_verified.json')
paths = (memory/'weight.json',memory/'validation.json',memory/'verified.json',physical,coverage)
files = {str(p):sha(p) for p in paths}
publish(base,files,'first_grasp_diagnostics_dec07','landmark_temporal_memory/shared_receipt.json',reserved_bytes=512_000_000)
PY
