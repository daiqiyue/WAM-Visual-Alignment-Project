#!/bin/bash
#SBATCH --job-name=cosmos-residual-goal-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:22:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/residual_goal_readout/archive-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
exec phase1/envs/models/bin/python -Bu - "$@" <<'PY'
import json
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import digest, publish

base = Path("alignment/research_week_20261204/residual_goal_readout").resolve()
fit = base / f"fit_CPU_{sys.argv[1]}"
oracle = base / f"oracle_CPU_{sys.argv[2]}"
trace = base / f"trace_CPU_{sys.argv[3]}"
read = lambda p: json.loads(p.read_bytes())
proof = read(fit/"verified.json")
assert proof["plus_training_inputs"] == proof["policy_rollouts"] == 0
assert proof["lock"] == digest(base/"execution.json")
assert proof["episodes"] == {"train": 308, "validation": 70}
assert proof["predictions_sha256"] == digest(fit/"clean_validation_predictions.json")
files = {str(p): digest(p) for p in (base/"execution.json", base/"handoff_budget.json", base/"oracle_lock.json",
        fit/"verified.json", fit/"clean_validation_predictions.json", oracle/"verified.json", trace/"verified.json")}
for p, h in proof["sources"].items():
    assert digest(Path(p)) == h
    data = read(Path(p))
    assert data["lock"] == proof["lock"] and data["plus_training_inputs"] == 0
    files.update(data["assets"])
    files[p] = h
for record in proof["fit"]:
    files[record["path"]] = record["sha256"]
diagnosis = read(oracle/"verified.json")
assert diagnosis["plus_training_inputs"] == diagnosis["new_policy_scores"] == 0
assert read(trace/"verified.json")["sha256"] == files[str(oracle/"verified.json")]
for p, h in diagnosis["sources"].items():
    assert digest(Path(p)) == h
    files[p] = h
    files[str(Path(p).with_name("suffix.npy"))] = read(Path(p))["suffix"]
assert len(proof["sources"]) == len(proof["fit"]) == 10 and len(diagnosis["rows"]) == 8
publish(base, files, "residual_goal_readout_dec07", "shared_receipt.json", reserved_bytes=512_000_000)
PY
