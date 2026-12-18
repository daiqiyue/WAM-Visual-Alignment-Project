#!/bin/bash
#SBATCH --job-name=cosmos-descent-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=alignment/research_week_20261204/release_orientation/descent-archive-%j.log
set -euo pipefail
cd /path/to/Conv_AI
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -Bu - "$1" <<'PY'
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

out = Path(sys.argv[1]).absolute()
receipt = out/'verified.json'
d = read(receipt)
assert len(d['rows'])==14 and d['plus_training_inputs']==0
files = dict(d['assets'])
files[str(receipt)] = sha(receipt)
for p,h in files.items():
    assert sha(Path(p))==h
publish(out.parents[1],files,'carry_and_placement_dec05',out.name+'_shared_receipt.json')
PY
