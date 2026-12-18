#!/bin/bash
#SBATCH --job-name=cosmos-clean-router-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/clean_outcome_router/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
base="$PWD/alignment/research_week_20261204/clean_outcome_router"
phase1/envs/models/bin/python -Bu - "$base" "$1" <<'PY'
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha

base = Path(sys.argv[1])
fit = base/f'fit_{sys.argv[2]}'
weights, proof, cases = fit/'weights.json',fit/'validation/verified.json',fit/'validation/cases.csv'
fit_data, check = read(weights),read(proof)
assert len(fit_data['train_ids'])==308 and check['starts']==70
assert sha(weights)==check['weights'] and sha(cases)==check['csv']
assets = dict(fit_data['sources'])
assets.update({str(p):sha(p) for p in (weights,proof,cases)})
assert sum(Path(p).name=='verified.json' and Path(p).parent.name.startswith('task_') for p in assets)==10
assert all(Path(p).is_relative_to(base) for p in assets)
bundle = fit/'fit_and_collection.tar.gz'
if not bundle.exists():
    index = {Path(p).relative_to(base).as_posix(): v for p, v in assets.items()}
    contents = {name: (base/name).read_bytes() for name in index}
    assert all(hashlib.sha256(contents[name]).hexdigest() == digest for name, digest in index.items())
    contents['SHA256.json'] = (json.dumps(index, indent=2) + '\n').encode()
    pending = bundle.with_suffix('.tmp')
    with pending.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
        with tarfile.open(mode='w', fileobj=compressed) as tar:
            for name, data in sorted(contents.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
    pending.replace(bundle)
with tarfile.open(bundle, mode='r:gz') as tar:
    index = json.load(tar.extractfile('SHA256.json'))
    assert index == {Path(p).relative_to(base).as_posix(): v for p, v in assets.items()}
    assert len(tar.getmembers()) == len(assets) + 1
    assert all(hashlib.sha256(tar.extractfile(name).read()).hexdigest() == digest for name, digest in index.items())
publish(base,{str(bundle):sha(bundle)},'clean_outcome_router_dec05','shared_receipt.json')
PY
