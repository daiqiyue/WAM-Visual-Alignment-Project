#!/bin/bash
#SBATCH --job-name=cosmos-lift-evidence-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/lift_alignment/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
phase1/envs/models/bin/python -Bu - "$1" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish

base = Path('alignment/research_week_20261204/lift_alignment').resolve()
mode = sys.argv[1]
if mode == 'probe':
    verified = json.loads((base/'probe_CPU_7601672/verified.json').read_text())
    assert verified['intervention_pairs'] == 13 and verified['plus_training_inputs'] == 0
    items = {name:sha for name,sha in verified['sources'].items() if Path(name).suffix == '.npy'}
    assert len(items) == 52 and sum(Path(p).stat().st_size for p in items) < 1_800_000
elif mode == 'readout':
    folder = base/'readout_GPU_7601780'
    verified = json.loads((folder/'verified.json').read_text())
    assert verified['plus_training_inputs'] == 0 and verified['new_policy_rollouts'] == 0
    items = {name:sha for name,sha in verified['input_hashes'].items() if Path(name).suffix == '.npz'}
    heads = folder/'heads.json'
    items[str(heads)] = sha256(heads.read_bytes()).hexdigest()
else:
    assert mode == 'motion'
    folder = base/'readout_GPU_7601780'
    verified = json.loads((folder/'motion_verified.json').read_text())
    assert verified['plus_training_inputs'] == 0 and verified['new_policy_rollouts'] == 0
    heads = folder/'motion_heads.json'
    items = {str(heads): sha256(heads.read_bytes()).hexdigest()}
publish(base, items, 'first_contact_active_lift_dec06', f'{mode}_shared_receipt.json', reserved_bytes=512_000_000)
PY
