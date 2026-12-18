"""Extend an existing shard's eligible hardware with one independently verified case-matched node."""
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import subprocess
from free_slot import HERE, digest, inspect, load, slots

study=HERE.parents[1]/'teacher_mean_alignment'
current='compute-node';other='compute-node';job='7548555';shard=3
dev=study/'evaluations/mean_teacher/development'
prior=HERE.parents[1]/'v133_new_visual_motion/development'
p=load(dev/'plan.json');old=load(prior/'plan.json');proof=load(prior/'verified_shard3.json')
raw=prior/'shard3'/('GPU_'+proof['job'])/'status.json';r=load(raw)
assert load(dev/'dispatch.json')['jobs'][str(shard)]==job and not (dev/'verified_shard3.json').exists()
assert p['renderer']==old['renderer'] and p['protocol']==old['protocol']
assert r['status']=='completed' and r['node']==other and r['reset']['all_four_exact'] and r['IPC']['bitwise_equal_physical_actions']
assert p['cases'][60:80]==[c['case_id'] for c in proof['rows']]==[c['case_id'] for c in r['results']]
assert r['eval_plan_sha256']==proof['eval_plan_sha256']==old['identity_sha256']
assert all(x['protocol_sha256']==p['protocol'] for x in proof['rows'])
assert other not in {load(f)['node'] for f in HERE.glob('*_failed_*/recovery.json')}
def eligible():
    info,line=inspect('job',job)
    if info.get('JobState')!='PENDING' or info.get('ReqNodeList')!=current:return False
    cmd=HERE.parent/'renderer_recovery_7537568/GPU.sbatch'
    assert info['JobId']==job and info['Command']==str(cmd) and f'{cmd} mean_teacher 3 WorkDir=' in line
    assert info['WorkDir']==str(HERE.parents[2]) and info['UserId'].endswith(f'({os.getuid()})')
    assert (info['Partition'],info['QOS'],info['Account'])==('coe-gpu','coe-ice','ece')
    assert {'cpu=8','mem=96G','gres/gpu:h100=1'}.issubset(info['ReqTRES'].split(','))
    return info['Reason'] in ('Priority','Resources')
if eligible():
    a,b=(slots(inspect('node',n)[0],8) for n in (current,other))
    if a==0 and b>=1 and eligible():
        out=subprocess.run(['scontrol','update','JobId='+job,'ReqNodeList='+other],capture_output=True,text=True)
        files=[dev/'plan.json',prior/'plan.json',prior/'verified_shard3.json',raw,Path(__file__)]
        entry=dict(utc=datetime.now(timezone.utc).isoformat(),job=job,shard=3,old=current,new=other,
                   result=out.returncode,stderr=out.stderr,old_slots=a,new_slots=b,no_policy_setting_changed=True,
                   proof_sha256={str(f):digest(f) for f in files})
        with (HERE/(job+'_placement.jsonl')).open('a') as f:f.write(json.dumps(entry)+'\n')
        print(entry['old'],entry['new'],entry['result'],flush=True);out.check_returncode()
    else:print('Original placement retained',a,b)
else:print('Already dispatched or moved')
