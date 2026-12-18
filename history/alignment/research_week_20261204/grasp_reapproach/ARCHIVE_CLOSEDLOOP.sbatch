#!/bin/bash
#SBATCH --job-name=cosmos-grasp-retry-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_reapproach/grasp-retry-archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu - "$1" <<'PY'
from pathlib import Path
import sys

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_reapproach import carry_return, return_retry

here = return_retry.HERE
mode = sys.argv[1]
if mode == 'retry':
    lock = return_retry.LOCK
    summary = here / 'return_retry_verified.json'
    accepted = [v['proof'] for r in read(summary)['rows'] if r['trajectories']
                for v in r['trajectories'].values()]
    assert len(accepted) == 48
elif mode == 'carry':
    lock = carry_return.LOCK
    summary = here / 'carry_return_verified.json'
    accepted = [r['direct_receipt']['path'] for r in read(summary)['rows'] if r['direct_receipt']]
    assert len(accepted) == 5
else:
    raise ValueError(mode)

assert read(summary)['lock'] == sha(lock)
files = {str(f): sha(f) for f in (summary, lock)}
for name in accepted:
    proof = Path(name)
    receipt = proof.with_name('verified.json')
    assert read(proof)['receipt'] == sha(receipt)
    files.update({str(p): sha(p) for p in (proof, receipt)})
    files.update({str(receipt.with_name(p)): h for p, h in read(receipt)['assets'].items()})
publish(here, files, f'research_week_grasp_reapproach_{mode}', f'{mode}_shared_receipt.json',
        reserved_bytes=560_000_000)
PY
