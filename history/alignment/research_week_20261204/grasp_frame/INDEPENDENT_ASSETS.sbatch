#!/bin/bash
#SBATCH --job-name=cosmos-fresh-long-full-scene-assets
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/grasp_frame/independent-assets-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
phase1/envs/models/bin/python -Bu - <<'PY'
import os
from unittest.mock import patch

from research_week_20261204.grasp_frame.fresh_headless import OUTPUT, base, design

reservation = design()
out = OUTPUT.parent / f"fresh_full_assets_CPU_{os.environ['SLURM_JOB_ID']}"
out.mkdir()
publish = base.publish


def publish_fresh_assets(directory, files, _scope, receipt, **options):
    return publish(directory, files, "fresh_grasp_full_scenes_dec06", receipt, **options)


with patch.object(base, "publish", publish_fresh_assets):
    result = base.stage(reservation["records"], out)
assert not base.missing_local(base.model_roots(reservation["records"]))
base.write(out / "verified.json", dict(manifest=base.sha(OUTPUT), result=result, cases=160,
           policy_actions=0, scored_rollouts=0, plus_training_inputs=0))
PY
