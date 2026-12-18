#!/bin/bash
#SBATCH --job-name=cosmos-preclosure-fit-smoke
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coe-ice
#SBATCH --partition=pace-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/research_week_20261204/preclosure_reobserve/fit-smoke-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
exec phase1/envs/models/bin/python -Bu - <<'PY'
from research_week_20261204.grasp_offset_transfer.visual_fit import load_calibration
from research_week_20261204.preclosure_reobserve.fit import HERE, LOCK, fit_task, load, metrics, read, sha, source, write

rows, grids, proof, rejected = load(0)
heads, prediction = fit_task(0,rows,grids,load_calibration()[0],read(source.SCENE)['0'])
assert heads and len(rows)==len(prediction)
validation = len({r['episode'] for r in rows if r['split']=='validation'})
scores = metrics(prediction,dict(validation=validation))
del scores['qualifies']
write(HERE/'fit_smoke.json',dict(lock=sha(LOCK),features=sha(proof),task=0,fit=scores,
                               rejected=rejected,plus_training_inputs=0,scored_policy_episodes=0))
print('Task-zero independent clean fitting smoke',scores,flush=True)
PY
