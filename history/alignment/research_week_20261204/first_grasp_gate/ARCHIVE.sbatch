#!/bin/bash
#SBATCH --job-name=cosmos-first-grasp-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/first_grasp_gate/archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base = Path("alignment/research_week_20261204/first_grasp_gate").resolve()
summary_path = base / "direct_verified.json"
lock = base / "direct_lock.json"
summary = read(summary_path)
assert summary["lock"] == sha(lock) and summary["plus_training_inputs"] == 0
assert len(summary["rows"]) == 320
files = {str(p): sha(p) for p in (summary_path, lock, base/"panel_lock.json", base/"fit.json",
                                 base/"clean_verified.json", base/"shadow_verified.json",
                                 base/"opportunity_bounds.json")}
receipts = [Path(r["receipt"]) for r in summary["rows"] if r["receipt"] is not None]
assert len(receipts) == len(set(receipts)) == summary["new_rollouts"]
for receipt in receipts:
    verified = receipt.with_name("verified.json")
    assert read(receipt)["source"] == sha(verified)
    for p in (receipt, verified):
        files[str(p)] = sha(p)
    for name, expected in read(verified)["assets"].items():
        p = verified.with_name(name)
        assert sha(p) == expected
        files[str(p)] = expected
publish(base, files, "first_grasp_gate_dec07", "shared_receipt.json", reserved_bytes=512_000_000)
PY
