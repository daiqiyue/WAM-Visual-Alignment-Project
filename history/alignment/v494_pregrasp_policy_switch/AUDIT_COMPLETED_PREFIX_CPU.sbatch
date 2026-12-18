#!/bin/bash
#SBATCH --job-name=cosmos-existing-switch-prefix-audit
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --no-requeue
#SBATCH --output=alignment/v494_pregrasp_policy_switch/prefix-audit-%j.log
set -euo pipefail
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/alignment:$PWD/alignment/scripts:$PWD/alignment/env_overlay:$PWD/phase1:$PWD/phase1/scripts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
phase1/envs/models/bin/python -B -u - <<'PYCODE'
from pathlib import Path
from unittest.mock import patch
from v494_pregrasp_policy_switch import evaluate as e
from v33.common import sha,write
from v166_clean_object_motion_readout.probe import slurm_done
plan,protocol=e.checked()
job='7260586';shard=1
slurm_done(job)
proof=e.BRANCH/f'verified_shard{shard}.json'
if not proof.exists():
    with patch.multiple(e.old,BASE=e.ROOT,OUT=e.OUT,BRANCH=e.BRANCH,PLAN=e.PLAN,ARM=e.ARM,Policy=e.Policy):
        e.old.audit(shard,job)
packet=e.read(proof)
assert packet['eval_plan_sha256']==plan['identity_sha256']
native=e.reference.raw_roster()
rows=[]
for case,row in zip(protocol['cases'][20:40],packet['rows'],strict=True):
    cid=case['case_id']
    switch=e.check_one(Path(row['metadata']).parent,case,row,native[cid],plan)
    rows.append(dict(case=cid,success=bool(row['success']),native=bool(native[cid]['success']),switch_step=switch))
assert len(rows)==20
result=dict(plan=plan['identity_sha256'],gpu_job=job,scope='Only first locked20Pluscases, not full120 or a new model',
    source=str(proof),source_sha256=sha(proof),rows=rows,cases=20,
    successes=sum(r['success'] for r in rows),native_successes=sum(r['native'] for r in rows),
    switched=sum(r['switch_step'] is not None for r in rows),
    gained=[r['case'] for r in rows if r['success'] and not r['native']],
    lost=[r['case'] for r in rows if not r['success'] and r['native']],new_scored_rollouts=0)
output=e.ROOT/'first_plus20_verified.json'
assert not output.exists();write(output,result)
print('EXISTING_SWITCH_PREFIX_VERIFIED',result['successes'],result['native_successes'],result['switched'],flush=True)
PYCODE
