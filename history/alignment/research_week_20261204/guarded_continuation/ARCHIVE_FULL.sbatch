#!/bin/bash
#SBATCH --job-name=cosmos-guarded-full-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/guarded_continuation/archive-full-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base = Path("alignment/research_week_20261204/guarded_continuation").resolve()
lock_path = base/"direct_full_lock.json"
scores_path = base/"direct_full_verified.json"
lock, scores = read(lock_path), read(scores_path)
assert scores["lock"] == sha(lock_path) and scores["plus_training_inputs"] == 0
assert len(scores["rows"]) == 60
shadow = Path(lock["shadow"])
files = {str(p):sha(p) for p in (lock_path, scores_path, shadow)}
rows = [r for r in scores["rows"] if r["case"] in lock["run_cases"]]
assert {r["case"] for r in rows} == lock["run_cases"].keys()
for r in rows:
    receipt = Path(r["receipt"])
    roll = receipt.with_name("verified.json")
    assert read(receipt)["lock"] == sha(lock_path) and read(receipt)["rollout"] == sha(roll)
    for p in (receipt, roll):
        files[str(p)] = sha(p)
    for name, expected in read(roll)["assets"].items():
        p = roll.with_name(name)
        assert sha(p) == expected
        files[str(p)] = expected
publish(base, files, "guarded_continuation_full_dec07", "shared_full_receipt.json", reserved_bytes=512_000_000)
PY
