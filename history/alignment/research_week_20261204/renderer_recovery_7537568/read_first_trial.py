"""Recheck the first fixed OOD trial after the renderer environment repair."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial

here=Path(__file__).resolve().parent
root=here.parents[2]
def read(p):
    return json.loads(p.read_bytes())
dev=root/'alignment/teacher_mean_alignment/evaluations/mean_none/development'
plan=read(dev/'plan.json')
protocol=read(root/'alignment/v110_key_selected_evaluation/evaluation_protocol.json')
assert plan['protocol']==protocol['identity_sha256'] and plan['cases']==[c['case_id'] for c in protocol['cases']]
case=protocol['cases'][20]
assert case['case_id']=='plus_t00_c0_v0_i07'
dest=Path(read(here/'handoff.json')['archive']).parents[2]/'rollouts/plus'/case['case_id']
job=read(dev/'dispatch.json')['jobs']['1']
assert job not in ('7538605','7537568') and read(dest/'trial_contract.json')['GPU_job']==job
row=check_trial(dest,case,dict(arm='mean_none',sha256=plan['point']['receipt']['sha256']),plan['protocol'],require_v94_observer=False)
assert read(dest/'metadata.json')['eval_plan_sha256']==plan['identity_sha256']
row['source']='mean_none fixed20k exposed development, renderer recovery'
result=dict(utc=datetime.now(timezone.utc).isoformat(),GPU_job=job,case=row,
    plan_sha256=plan['identity_sha256'],scope='First prelisted OOD trial only, not the shard or overall OOD.',
    files={f:hashlib.sha256((dest/f).read_bytes()).hexdigest() for f in ('metadata.json','actions.npy','simulator_rollout.mp4')})
with (here/'first_scored_case.json').open('x') as f:
    json.dump(result,f,indent=2)
print(row['case_id'],row['success'],row['steps'])
