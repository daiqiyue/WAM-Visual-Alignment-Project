#!/bin/bash
#SBATCH --job-name=cosmos-flange-evidence
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/kinematic_camera_calibration/translation-archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
phase1/envs/models/bin/python -Bu - "$@" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base = Path('alignment/research_week_20261204/kinematic_camera_calibration').resolve()
lock = base / 'translation_control_lock.json'
protocol = base / 'translation_control_protocol.md'
files = {lock: sha(lock), protocol: sha(protocol)}
stages = sys.argv[1:]
assert stages in (['clean'], ['clean', 'viewpoint'])
n = 0
for stage in stages:
    summary = base / f'translation_{stage}.json'
    values = read(summary)
    assert values['lock'] == sha(lock) and values['plus_training_inputs'] == 0
    files[summary] = sha(summary)
    for row in values['rows']:
        receipt = Path(row['receipt'])
        proof = read(receipt)
        assert proof['variant'] == 'flange_translation' and proof['case'] == row['case'] and proof['execution'] == sha(lock)
        reset = receipt.parents[1] / 'qualified_start.json'
        assert read(reset)['first'] == read(reset)['second'] == proof['first']
        files.update({receipt: sha(receipt), reset: sha(reset)})
        files.update({receipt.with_name(name): digest for name, digest in proof['assets'].items()})
        n += 1
assert n == (20 if stages == ['clean'] else 60)
manifest = {str(path.relative_to(base)): digest for path, digest in files.items()}
bundle = base / f"flange_translation_{'_'.join(stages)}_evidence.zip"
if not bundle.exists():
    with TemporaryDirectory(dir=base) as temp:
        stage = Path(temp) / bundle.name
        with ZipFile(stage, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for path, digest in manifest.items():
                data = (base / path).read_bytes()
                assert hashlib.sha256(data).hexdigest() == digest
                archive.writestr(path, data)
            archive.writestr('SHA256.json', json.dumps(manifest, indent=2) + '\n')
        stage.replace(bundle)
with ZipFile(bundle) as archive:
    assert set(archive.namelist()) == set(manifest) | {'SHA256.json'}
    assert json.loads(archive.read('SHA256.json')) == manifest
    assert all(hashlib.sha256(archive.read(path)).hexdigest() == digest for path, digest in manifest.items())
publish(base, {str(bundle): sha(bundle)}, 'flange_translation_closedloop', f'shared_translation_{n}.json', reserved_bytes=512_000_000)
PY
