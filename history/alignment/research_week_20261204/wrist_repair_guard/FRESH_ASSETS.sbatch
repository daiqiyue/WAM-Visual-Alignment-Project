#!/bin/bash
#SBATCH --job-name=cosmos-wrist-guard-fresh-assets
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:32:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/wrist_repair_guard/fresh-assets-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu - <<'PY'
import os
from research_week_20261204.wrist_repair_guard.qualify_fresh import HERE, OUTPUT, checked, reset

manifest = checked()
directory = HERE / f"fresh_assets_CPU_{os.environ['SLURM_JOB_ID']}"
directory.mkdir()
copied = reset.stage(manifest['records'], directory)
assert not reset.missing_local(reset.model_roots(manifest['records']))
reset.write(directory/'verified.json', dict(manifest=reset.sha(OUTPUT), data=copied,
            scored_rollouts=0, policy_steps=0, plus_training_inputs=0))
print('Sealed official dependencies verified', copied, flush=True)
PY
