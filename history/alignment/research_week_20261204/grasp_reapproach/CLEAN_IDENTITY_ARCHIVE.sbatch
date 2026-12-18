#!/bin/bash
#SBATCH --job-name=cosmos-carry-identity-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_reapproach/carry-identity-archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base = Path('alignment/research_week_20261204/grasp_reapproach').resolve()
folder = base / 'clean_carry_identity'
fit = read(folder / 'verified.json')
assert fit['lock'] == sha(folder / 'lock.json')
assert fit['plus_training_inputs'] == fit['new_policy_rollouts'] == 0
assert len(fit['sources']) == 10
files = {str(folder / 'heads.json'): fit['heads']}
for name, digest in fit['sources'].items():
    receipt = Path(name)
    assert sha(receipt) == digest
    features = receipt.with_name('features.npz')
    files[str(features)] = read(receipt)['features']
publish(base, files, 'clean_carry_identity_dec07', 'clean_carry_identity/shared_receipt.json',
        reserved_bytes=512_000_000)
PY
