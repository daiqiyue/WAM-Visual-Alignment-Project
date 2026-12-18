"""Use an additional historical clean-shard proof if the two active shards compete for one GPU."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from free_slot import HERE, inspect, slots, load, digest

job='7547785'
new='compute-node'
study=HERE.parents[1]/'teacher_mean_alignment'
dev=study/'evaluations/mean_teacher/development'
paired=study/'evaluations/mean_task/development'
prior=HERE.parents[1]/'v210_foreground_direct_trial/development'
other='7547790'
assert load(dev/'dispatch.json')['jobs']['0']==job and load(paired/'dispatch.json')['jobs']['4']==other
locked=load(dev/'plan.json')
history=load(prior/'plan.json')
proof=load(prior/'verified_shard0.json')
raw=prior/'shard0'/('GPU_'+proof['job'])/'status.json'
r=load(raw)
assert proof['job']=='7212725' and r['status']=='completed' and r['node']==new
assert r['reset']['all_four_exact'] and r['IPC']['bitwise_equal_physical_actions']
assert locked['renderer']==history['renderer'] and locked['protocol']==history['protocol']
assert locked['cases'][:20]==[v['case_id'] for v in proof['rows']]
assert all(v['protocol_sha256']==locked['protocol'] for v in proof['rows'])
assert r['eval_plan_sha256']==proof['eval_plan_sha256']==history['identity_sha256']
assert new not in {load(p)['node'] for p in HERE.glob('*_failed_*/recovery.json')}
given,line=inspect('job',job)
if given['JobState']!='PENDING':
    print('already allocated',given['JobState']);sys.exit(0)
program=HERE.parent/'renderer_recovery_7537568/GPU.sbatch'
assert given['Command']==str(program) and f'{program} mean_teacher 0 WorkDir=' in line
assert given['UserId'].endswith(f'({os.getuid()})') and given['Account']=='ece' and given['Partition']=='coe-gpu' and given['QOS']=='coe-ice'
assert {'cpu=8','mem=96G','gres/gpu:h100=1'}.issubset(given['ReqTRES'].split(','))
also,_=inspect('job',other)
before=given['ReqNodeList']
if new==before or slots(inspect('node',new)[0],8)<1:
    print('alternate unnecessary or unavailable');sys.exit(0)
available=slots(inspect('node',before)[0],8)
if available>0 and not (also['ReqNodeList']==before and also['JobState']=='PENDING' and available==1):
    print('current fits');sys.exit(0)
final,_=inspect('job',job)
if final['JobState']!='PENDING' or final['ReqNodeList']!=before:
    print('job advanced before placement');sys.exit(0)
change=subprocess.run(['scontrol','update','JobId='+job,'ReqNodeList='+new],capture_output=True,text=True)
proof_files=[prior/'plan.json',prior/'verified_shard0.json',raw,dev/'plan.json',dev/'dispatch.json']
event=dict(utc=datetime.now(timezone.utc).isoformat(),job=job,old=before,new=new,old_free_8core_slots=available,
           shared_request=other,case_proof=proof['job'],sources={str(p):digest(p) for p in proof_files},
           outcome_used_for_placement=False,changed='Requested node only; all scientific settings and runtime guards unchanged.',
           returncode=change.returncode,stderr=change.stderr)
with (HERE/'teacher_clean_additional_node_7547785.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
print(event['job'],before,new,change.returncode,change.stderr,flush=True)
change.check_returncode()
