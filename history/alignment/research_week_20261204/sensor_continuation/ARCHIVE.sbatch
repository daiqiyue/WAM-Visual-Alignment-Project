#!/bin/bash
#SBATCH --job-name=cosmos-sensor-continuation-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:24:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/sensor_continuation/archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - "$@" <<'PY'
from pathlib import Path
import sys

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base=Path("alignment/research_week_20261204").resolve()
sensor=base/"sensor_continuation"
late=base/"late_landmarks"
fit=late/f"fit_CPU_{sys.argv[1]}"
scored=sensor/"full_verified.json"
policy=read(scored)
alignment=read(fit/"verified.json")
assert policy["lock"] == sha(sensor/"lock.json")
assert policy["plus_training_inputs"] == alignment["plus_training_inputs"] == 0
assert len(policy["rows"]) == 60 and len(alignment["sources"]) == 10
assert alignment["lock"] == sha(late/"lock.json")
assert alignment["validation_sha256"] == sha(fit/"validation.json")
assert alignment["models_sha256"] == sha(fit/"models.json")
files={str(p):sha(p) for p in (sensor/"lock.json", sensor/"trigger_audit.json",sensor/"smoke_verified.json",scored,
                               late/"lock.json",fit/"verified.json",fit/"validation.json",fit/"models.json")}
for row in policy["rows"]:
    if row["reused"]:
        continue
    path=Path(row["receipt"])
    files[str(path)] = sha(path)
    for name,digest in row["assets"].items():
        assert sha(path.with_name(name)) == digest
        files[str(path.with_name(name))] = digest
    video=path.with_name("simulator_rollout.mp4")
    if video.exists():
        files[str(video)] = sha(video)
for name,digest in alignment["sources"].items():
    path=Path(name)
    assert sha(path)==digest
    files[name]=digest
    for filename,h in read(path)["assets"].items():
        assert sha(path.with_name(filename))==h
        files[str(path.with_name(filename))]=h
publish(base, files,"sensor_continuation_and_late_landmarks_dec07",
        "sensor_continuation/shared_receipt.json",reserved_bytes=512_000_000)
PY
