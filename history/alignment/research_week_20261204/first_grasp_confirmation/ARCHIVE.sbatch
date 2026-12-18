#!/bin/bash
#SBATCH --job-name=cosmos-first-grasp-confirm-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=pace-cpu
#SBATCH --qos=coe-ice
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/first_grasp_confirmation/archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

home = Path('alignment/research_week_20261204/first_grasp_confirmation').resolve()
result, lock, table = (home/p for p in ('verified.json', 'execution.json', 'paired.csv'))
proof = read(result)
assert sha(lock) == proof['lock'] and sha(table) == proof['csv']
assert len(proof['rows']) == 159 and proof['plus_training_inputs'] == 0
fixed = (result, lock, table, home/'reservation.json')
files = {p:sha(p) for p in fixed}
for row in proof['rows']:
    for arm, ref in row['receipts'].items():
        p = Path(ref)
        r = read(p)
        assert r['case'] == row['case'] and r['condition'] == arm and int(r['success']) == row[arm]
        assert r['execution'] == proof['lock']
        files[p] = sha(p)
        for name, digest in r['assets'].items():
            asset = p.with_name(name)
            assert sha(asset) == digest
            files[asset] = digest
        if arm == 'guarded':
            guard = p.with_name('guard_certificate.json')
            assert read(guard)['receipt'] == files[p]
            files[guard] = sha(guard)
    router = Path(row['receipts']['router'])
    gate = router.parents[2]/'observed_gate.json'
    assert read(gate)['router_digest'] == sha(router)
    files[gate] = sha(gate)
bundle = home/'verified_confirmation_evidence.zip'
contents = {str(p.relative_to(home)):h for p,h in files.items()}
with ZipFile(bundle,'x',compression=ZIP_DEFLATED,compresslevel=6) as archive:
    for path in files:
        archive.write(path,str(path.relative_to(home)))
    archive.writestr('SHA256.json',json.dumps(contents,indent=2)+'\n')
with ZipFile(bundle) as archive:
    assert set(archive.namelist()) == set(contents) | {'SHA256.json'}
    assert all(sha256(archive.read(name)).hexdigest() == h for name,h in contents.items())
publish(home,{str(bundle):sha(bundle)},'first_grasp_confirmation_dec07','shared_receipt.json',reserved_bytes=512_000_000)
PY
