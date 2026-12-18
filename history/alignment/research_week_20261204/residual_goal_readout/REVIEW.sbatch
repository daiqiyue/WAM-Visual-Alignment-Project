#!/bin/bash
#SBATCH --job-name=cosmos-residual-goal-review
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/residual_goal_readout/review-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu - "$@" <<'PY'
from pathlib import Path
import sys

from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.residual_goal_readout.paired_uncertainty import verify

base = Path("alignment/research_week_20261204/residual_goal_readout").resolve()
fit = base / f"fit_CPU_{sys.argv[1]}"
entry = base / f"entry_CPU_{sys.argv[2]}"
archive = read(base/"shared_receipt.json")
assert archive["files"][str(fit/"verified.json")] == sha(fit/"verified.json")
source = base/"entry_readback.json"
readback = read(source)
proof = entry/"verified.json"
assert sha(proof) == readback["source_sha256"]
assert read(proof)["lock"] == sha(base/"entry_lock.json")
assert readback["new_policy_scores"] == readback["plus_training_inputs"] == 0
uncertainty = fit/"paired_uncertainty.json"
verify(fit, uncertainty)
files = {str(p): sha(p) for p in (source, proof, uncertainty, base/"entry_lock.json")}
for row_path in sorted(entry.glob("worker_*/*/verified.json")):
    files[str(row_path)] = sha(row_path)
    row = read(row_path)
    if row["entry_actions"]:
        suffix = row_path.with_name("suffix.npy")
        assert sha(suffix) == row["suffix"]
        files[str(suffix)] = row["suffix"]
publish(base, files, "residual_goal_readout_dec07", "shared_review_receipt.json", reserved_bytes=512_000_000)
PY
