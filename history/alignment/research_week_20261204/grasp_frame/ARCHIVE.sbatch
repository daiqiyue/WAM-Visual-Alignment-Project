#!/bin/bash
#SBATCH --job-name=cosmos-grasp-frame-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_frame/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
phase1/envs/models/bin/python -Bu - "$1" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish

base = Path('alignment/research_week_20261204/grasp_frame').resolve()
mode = sys.argv[1]
if mode == 'physical':
    terminal = base/'physical_CPU_7602358'/'verified.json'
    proof = json.loads(terminal.read_text())
    assert proof['physical_trajectories'] == 54 and proof['plus_training_inputs'] == proof['policy_rollouts'] == 0
    assets = {p:h for p,h in proof['sources'].items() if Path(p).suffix == '.npy'}
    assert len(assets) == 108
elif mode == 'visual':
    result = base/'visual_GPU_7602469'
    proof = json.loads((result/'verified.json').read_text())
    assert proof['no_plus_training_inputs'] and proof['policy_rollouts'] == 0
    heads = result/'heads.json'
    assets = {p:h for p,h in proof['sources'].items() if Path(p).suffix == '.npz'}
    assets[str(heads)] = sha256(heads.read_bytes()).hexdigest()
else:
    assert mode == 'development'
    proof = json.loads((base/'development_verified.json').read_text())
    assert proof['new_scored_rollouts'] == 76 and proof['plus_training_inputs'] == 0
    assets = {}
    for row in proof['rows']:
        for trial in row['trial'].values():
            receipt = Path(trial['receipt'])
            record = json.loads(receipt.read_text())
            for name in ('actions.npy', 'initial_sim_state.npy'):
                assets[str(receipt.with_name(name))] = record['assets'][name]
    assert len(assets) == 152
publish(base, assets, 'grasp_frame_dec06', f'{mode}_shared_receipt.json', reserved_bytes=512_000_000)
PY
