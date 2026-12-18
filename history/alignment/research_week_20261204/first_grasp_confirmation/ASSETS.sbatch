#!/bin/bash
#SBATCH --job-name=cosmos-first-grasp-confirm-assets
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:35:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/first_grasp_confirmation/assets-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu - <<'PY'
import os
from research_week_20261204.first_grasp_confirmation.reserve import HERE, OUTPUT, design, reset

manifest = design()
directory = HERE/f"assets_CPU_{os.environ['SLURM_JOB_ID']}"
directory.mkdir()
sources = reset.stage(manifest['records'],directory)
assert not reset.missing_local(reset.model_roots(manifest['records']))
reset.write(directory/'verified.json',dict(reservation=reset.sha(OUTPUT),data=sources,
                                           scored_rollouts=0,plus_training_inputs=0))
print('Official dependencies verified',sources,flush=True)
PY
