#!/bin/bash
#SBATCH --job-name=cosmos-donor-prior-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/donor_transfer_prior/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
base="$PWD/alignment/research_week_20261204/donor_transfer_prior"
phase1/envs/models/bin/python -Bu - "$base" "$1" "$2" <<'PY'
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha

base = Path(sys.argv[1])
if sys.argv[2]=='followup':
    cal = base/'selective_calibration.json'
    comparison = base/'selective_clean/verified.json'
    cases = comparison.with_name('cases.csv')
    replay = base/f'replay_{sys.argv[3]}/verified.json'
    guide, selection, trace = read(cal), read(comparison), read(replay)
    assert selection['calibration']==sha(cal) and selection['csv']==sha(cases)
    assert selection['weights']==guide['weights'] and trace['physical_replays']==24
    publish(base,{str(p):sha(p) for p in (cal,comparison,cases,replay)},
            'donor_transfer_prior_dec05','followup_shared_receipt.json')
    sys.exit(0)
weights = base/f'weights_{sys.argv[2]}.json'
folder = base/f'clean_{sys.argv[3]}'
result, csv = folder/'verified.json', folder/'cases.csv'
model, checked = read(weights), read(result)
assert checked['weights']==sha(weights) and checked['csv']==sha(csv)
assert len(model['train_ids'])==308 and checked['coverage']['starts']==70
assets = {**model['sources'], **checked['sources'], **checked['assets']}
assets.update({str(p):sha(p) for p in (weights,result,csv,base/'training_pool_check.json')})
assert len(assets)==34 and all(Path(p).is_relative_to(base) for p in assets)
publish(base,assets,'donor_transfer_prior_dec05','shared_receipt.json')
PY
