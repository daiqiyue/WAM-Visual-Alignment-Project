#!/bin/bash
#SBATCH --job-name=cosmos-transport-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/transport_warp/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -Bu - "$1" <<'PY'
from pathlib import Path
import sys
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha
from research_week_20261204.transport_warp.control import HERE

root = HERE/f'clean_{sys.argv[1]}'
result, csv = root/'verified.json', root/'cases.csv'
audit = read(result)
assert len(audit['rows'])==210 and audit['plus_training_inputs']==0
assert audit['csv']==sha(csv)
assets = dict(audit['assets'])
assets.update({str(result):sha(result),str(csv):sha(csv)})
publish(HERE,assets,'transport_warp_dec05','clean_shared_receipt.json')
PY
