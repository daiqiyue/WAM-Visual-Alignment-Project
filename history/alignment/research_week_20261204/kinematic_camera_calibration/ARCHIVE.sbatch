#!/bin/bash
#SBATCH --job-name=cosmos-kinematic-evidence
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/kinematic_camera_calibration/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$1" == visual ]]; then
    run="$PWD/alignment/research_week_20261204/kinematic_camera_calibration/visual_GPU_$2"
    if [[ ! -f "$run/paired_visual_readback.json" ]]; then
        phase1/envs/models/bin/python -Bu -m research_week_20261204.kinematic_camera_calibration.visual_readback "$run"
    fi
fi
phase1/envs/models/bin/python -Bu - "$@" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

week = Path('alignment/research_week_20261204').resolve()
base = week / 'kinematic_camera_calibration'
if sys.argv[1] == 'cpu':
    clearance = week / 'release_clearance'
    release = clearance / 'CPU_7589388/verified.json'
    geometry = base / 'CPU_7589474/verified.json'
    trial = read(release)
    assert trial['lock'] == sha(clearance / 'clean_lock.json') and trial['actual_trajectories'] == 97
    assert all(sha(Path(path)) == digest for path, digest in trial['sources'].items())
    assert read(geometry)['lock'] == sha(base / 'geometry_lock.json') and len(read(geometry)['rows']) == 16632
    paths = [release, geometry, clearance / 'clean_lock.json', base / 'geometry_lock.json', *map(Path, trial['sources'])]
    bundle = base / 'clean_and_geometry_evidence.zip'
    destination, name = 'kinematic_calibration_clean_geometry', 'shared_cpu_geometry.json'
    standalone = {}
else:
    assert sys.argv[1] == 'visual' and int(sys.argv[2]) > 0
    source = base / f'visual_GPU_{sys.argv[2]}'
    result = read(source / 'verified.json')
    assert result['lock'] == sha(base / 'visual_lock.json')
    assert result['checkpoint'] == sha(source / 'head.npz') and result['fit'] == sha(source / 'fit.json')
    assert len(result['validation_episodes']) == 70 and result['plus_training_inputs'] == 0
    audit = source / 'paired_visual_readback.json'
    assert read(audit)['source'] == sha(source / 'verified.json') and read(audit)['source_checkpoint'] == result['checkpoint']
    paths = [base / 'visual_lock.json', source / 'fit.json', source / 'verified.json', audit]
    standalone = {str(source / 'head.npz'): result['checkpoint']}
    bundle = base / f'clean_visual_evidence_{sys.argv[2]}.zip'
    destination, name = 'kinematic_calibration_visual_readout', 'shared_visual.json'
manifest = {str(path.relative_to(week)): sha(path) for path in paths}
if not bundle.exists():
    with TemporaryDirectory(dir=base) as temp:
        stage = Path(temp) / bundle.name
        with ZipFile(stage, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for path, digest in manifest.items():
                data = (week / path).read_bytes()
                assert hashlib.sha256(data).hexdigest() == digest
                archive.writestr(path, data)
            archive.writestr('SHA256.json', json.dumps(manifest, indent=2) + '\n')
        stage.replace(bundle)
with ZipFile(bundle) as archive:
    assert set(archive.namelist()) == set(manifest) | {'SHA256.json'}
    assert json.loads(archive.read('SHA256.json')) == manifest
    assert all(hashlib.sha256(archive.read(path)).hexdigest() == digest for path, digest in manifest.items())
publish(base, dict(standalone, **{str(bundle): sha(bundle)}), destination, name, reserved_bytes=512_000_000)
PY
