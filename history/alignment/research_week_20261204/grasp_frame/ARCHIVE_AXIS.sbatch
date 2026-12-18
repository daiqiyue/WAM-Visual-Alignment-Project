#!/bin/bash
#SBATCH --job-name=cosmos-grasp-axis-archive
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_frame/axis-archive-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/alignment"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from pathlib import Path
from research_week_20261204.camera_geometry_gate.qualify import read, sha
from research_week_20261204.grasp_handoff.archive import publish

base = Path('alignment/research_week_20261204').resolve()
grasp = base/'grasp_frame'
proof, heads = grasp/'axis_alignment_verified.json', grasp/'axis_alignment_heads.json'
evidence = read(proof)
assert evidence['weights'] == sha(heads) and evidence['plus_training_inputs'] == 0
assert all(sha(Path(p)) == h for p,h in evidence['sources'].items())
files = (proof, heads, grasp/'axis_alignment_findings.md',
         base/'first_grasp_gate/residual_stage_readback.json')
publish(base,{str(p):sha(p) for p in files},'grasp_axis_dec07','grasp_axis_archive_receipt.json',
        reserved_bytes=560_000_000)
PY
