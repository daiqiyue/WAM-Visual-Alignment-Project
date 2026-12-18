#!/bin/bash
#SBATCH --job-name=cosmos-guarded-pilot-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:22:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/guarded_continuation/archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - "$@" <<'PY'
from pathlib import Path
import sys

from research_week_20261204.camera_geometry_gate.qualify import read,sha
from research_week_20261204.grasp_handoff.archive import publish

base=Path("alignment/research_week_20261204/guarded_continuation").resolve()
physical=base/f"physics_CPU_{sys.argv[1]}"/"verified.json"
shadow=base/f"shadow_smoke_CPU_{sys.argv[2]}"/"verified.json"
audit=base/"direct_smoke_verified.json"
trial=read(audit)
assert read(physical)["source"]==sha(audit)
assert trial["plus_training_inputs"]==read(physical)["plus_training_inputs"]==read(shadow)["plus_training_inputs"]==0
lock=base/"direct_smoke_lock.json"
assert trial["lock"]==sha(lock)
cal=base/"clean_calibration/calibration.json"
support=base/"clean_verified.json"
assert read(support)["calibration"]==sha(cal)==read(shadow)["calibration"]
paths=(physical,shadow,audit,lock,cal,support,base/"eligibility.json",cal.with_name("calibration_rows.json"))
files={str(p):sha(p) for p in paths}
for row in trial["rows"]:
    if not row["receipt"]:
        continue
    path=Path(row["receipt"])
    roll=path.with_name("verified.json")
    assert read(path)["rollout"]==sha(roll)
    for name,h in read(roll)["assets"].items():
        assert sha(path.with_name(name))==h
        files[str(path.with_name(name))]=h
    files[str(path)]=sha(path)
    files[str(roll)]=sha(roll)
    video=path.with_name("simulator_rollout.mp4")
    if video.is_file():
        files[str(video)]=sha(video)
publish(base,files,"guarded_continuation_pilot_dec07","shared_pilot_receipt.json",reserved_bytes=512_000_000)
PY
