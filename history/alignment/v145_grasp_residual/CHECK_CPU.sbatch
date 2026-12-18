#!/bin/bash
#SBATCH --job-name=v145-grasp-residual-check
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v145_grasp_residual/check-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
phase1/envs/models/bin/python -B -u - <<'PY'
import os
from v145_grasp_residual import qualify as q

original = q.read(q.TARGETS)
plan = q.matched_schedule()
assert original['identity_sha256'] == q.digest({k:v for k,v in original.items() if k!='identity_sha256'})
keys = {q.key(r) for r in original['data']['train']}
assert keys == {q.key(r['label']) for r in plan['schedule'] if r['label']}
assert {q.key(r) for r in plan['calibration']} <= keys
assert original['clean_only'] and original['future_delay_is_not_a_predictor']
print(q.tests(), flush=True)
files = (q.BASE/'qualify.py', q.BASE/'QUALIFY_GPU.sbatch', q.TARGETS, q.BASE.parent/'v143_spatial_grasp_policy/GPU_ENV.sh')
out = q.BASE/'CPU_completed.json'
assert not out.exists()
q.write(out,dict(job=os.environ['SLURM_JOB_ID'], checks=q.tests(), source_sha256={str(p):q.sha(p) for p in files}))
PY
