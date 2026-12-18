#!/bin/bash
#SBATCH --job-name=cosmos-registered-continuation-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/registered_continuation/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
phase1/envs/models/bin/python -Bu - <<'PY'
import json
from pathlib import Path

from research_week_20261204.grasp_handoff.archive import digest, publish

base = Path("alignment/research_week_20261204/registered_continuation").resolve()
lock, report, table, smoke = (base/name for name in ("experiment_lock.json", "verified.json",
                                                     "paired.csv", "smoke_verified.json"))
finished = json.loads(report.read_bytes())
assert finished["lock"] == digest(lock) and finished["csv"] == digest(table)
assert finished["new_rollouts"] == 33 and len(finished["rows"]) == 60
assert finished["plus_training_inputs"] == 0
files = {str(p): digest(p) for p in (lock, report, table, smoke, base/"reference_audit.json",
                                    base/"handoff_readback.json")}
for row in finished["rows"]:
    if not row["ran"]:
        continue
    receipt = Path(row["receipt"])
    assert receipt.is_relative_to(base/"runs")
    proof = json.loads(receipt.read_bytes())
    assert proof["execution"] == finished["lock"] and proof["case"] == row["case"]
    files[str(receipt)] = digest(receipt)
    files[str(receipt.with_name("continuation.json"))] = proof["continuation"]
    files.update({str(receipt.with_name(name)): h for name, h in proof["assets"].items()})
assert len(files) == 336
publish(base, files, "registered_continuation_dec07", "shared_receipt.json",
        reserved_bytes=512_000_000)
PY
