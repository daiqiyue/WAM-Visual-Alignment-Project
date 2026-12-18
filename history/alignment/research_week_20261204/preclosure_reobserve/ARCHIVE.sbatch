#!/bin/bash
#SBATCH --job-name=cosmos-preclosure-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/preclosure_reobserve/archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

root = Path('alignment/research_week_20261204/preclosure_reobserve').resolve()
result = read(root/'clean_fit_verified.json')
assert result['lock']==sha(root/'clean_lock.json') and result['plus_training_inputs']==0
assert result['heads']==sha(root/'heads.json') and len(result['proofs'])==10
files = {str(root/'heads.json'):result['heads']}
for name,digest in result['proofs'].items():
    receipt = Path(name)
    assert sha(receipt)==digest
    files[str(receipt.with_name('grids.npz'))] = read(receipt)['assets']['grids.npz']
publish(root,files,'preclosure_reobserve_dec07','clean_shared_receipt.json',reserved_bytes=512_000_000)
PY
