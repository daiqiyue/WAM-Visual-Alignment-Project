#!/bin/bash
#SBATCH --job-name=cosmos-wrist-guard-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/wrist_repair_guard/archive-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.wrist_repair_guard.compare import HERE, LOCK, read, sha

result = read(HERE/'development_verified.json')
assert result['lock'] == sha(LOCK) and result['direct'] == 221 and len(result['rows']) == 320
archives = {Path(row['source']['archive']) for row in result['rows'] if row['source']}
assert all(path.is_relative_to(HERE) and path.name == 'actions.zip' for path in archives)
publish(HERE, {str(path): sha(path) for path in archives}, 'wrist_repair_guard_dec07',
        'shared_receipt.json', reserved_bytes=512_000_000)
PY
