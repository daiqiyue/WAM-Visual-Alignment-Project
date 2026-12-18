"""Fixed20k fullclean trials; independentC0 with identical optimizer/sample schedules."""
import argparse,json,os,random
from pathlib import Path
import numpy as np
import torch
from v6.data import Windows
from v6.checkpoint import save,load
from v6.storage import checkpoint_destination
from v34 import safe_storage
from .common import BASE,ARMS,allocation,plan,sources,location,now,write,sha
from .runtime import Runtime
from .update import update,validate
from .utils import optimizer,fingerprint,restore_test,sampler_test,snapshot

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--target',type=int,choices=[5000,10000,15000,20000],required=True);a=p.parse_args()
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    identity=plan();sources(identity)
    admission=json.loads((BASE/'qualification_all_verified.json').read_text());assert admission['status']=='completed'
    weight=json.loads((BASE/'calibration_completed.json').read_text())['alignment_weight']
    start=a.target-5000;out=location(a.arm,a.target);assert not out.exists();out.mkdir(parents=True)
    safe_storage.BASE=BASE;safe_storage.storage_check(1_000_000_000)
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);random.seed(0);np.random.seed(0)
    status=dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],arm=a.arm,start=start,target=a.target,updates=start,innovation_weight=0)
    write(out/'status.json',status)
    runtime=Runtime(out,a.arm);initial=fingerprint(runtime.model)
    assert initial==admission['common_initial_all_trainables_sha256']
    snapshot(out,identity);opt=optimizer(runtime);train,val=Windows('train'),Windows('validation')
    if start:
        proof=json.loads((BASE/f'{a.arm}_{start}_verified.json').read_text());assert proof['status']=='completed'
        assert sha(proof['checkpoint'])==proof['checkpoint_sha256']
        state=load(proof['checkpoint'],runtime,opt)
        assert state['step']==start
        train.coverage=set(state['coverage']['windows']);train.episodes_used=set(state['coverage']['episodes'])
        write(out/'resume_origin.json',dict(checkpoint=proof['checkpoint'],checkpoint_sha256=proof['checkpoint_sha256'],step=start))
    reference=[json.loads(s) for s in (location(a.arm,16,True)/'updates.jsonl').read_text().splitlines()]
    fields=['sample','action_loss','representation_loss','video_loss','grad_norm','alignment_weight']
    for step in range(start,a.target+1):
        if step==start or step==a.target or step%1000==0:
            result=validate(runtime,val,list(range(142)))
            write(out/f'validation_{step:05d}.json',result)
            with (out/'validation_curve.jsonl').open('a') as stream:stream.write(json.dumps(dict(step=step,**{k:v for k,v in result.items() if k!='samples'}))+'\n')
        if step==a.target:break
        row=update(runtime,train,train.get(step),step,opt,weight,diagnostic=(step==start))
        if not start and step<16:
            assert {k:row[k] for k in fields}=={k:reference[step][k] for k in fields},('qualifiedprefix mismatch',a.arm,step)
            if step==15:write(out/'positive16_prefix_exact.json',dict(passed=True,actual_main_updates=16,independent_C0=True))
        with (out/'updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        if (step+1)%100==0:
            status.update(updates=step+1);write(out/'status.json',status);print(json.dumps(dict(arm=a.arm,step=step+1,action=row['action_loss'],representation=row['representation_loss'])),flush=True)
        if (step+1)%1000==0:
            safe_storage.storage_check(500_000_000);save(out/'latest.pt',runtime,opt,step+1,train.coverage_report())
    restored=restore_test(runtime,train,train.get(a.target),a.target,opt,weight,out/'latest.pt',update)
    sampled=sampler_test(runtime,val.get(0)['current'])
    cost=runtime.teacher.cost() if runtime.teacher else dict(actual_encoded_clips=0,loss_only=True)
    write(out/'GPU_completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],arm=a.arm,target=a.target,start=start,
        plan_sha256=identity['identity_sha256'],checkpoint=str(checkpoint_destination(out/'latest.pt')),checkpoint_sha256=sha(out/'latest.pt'),
        restoration=restored,sampler=sampled,teacher_cost=cost,coverage=train.coverage_report(),
        initial_all_trainables_sha256=initial,alignment_weight=weight,innovation_weight=0,new_rollouts=0))
    status.update(status='completed',updates=a.target);write(out/'status.json',status)
    print('Completed locked segment with full state/native sampler restore',a.arm,a.target,flush=True)
if __name__=='__main__':main()
