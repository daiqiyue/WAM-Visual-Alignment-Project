"""Actual full-clean segments, independent C0 then exact own-state continuation."""
import argparse,json,random
import numpy as np
import torch
from v33.common import allocation,write,sha,now,digest,ROOT
from v6.checkpoint import save,load
from v6.data import Windows
from v6.readout import tensor_digest
from v67_arps.utils import fingerprint,restore_test,snapshot
from v34 import safe_storage
from .core import BASE,ARMS,Runtime,optimizer,plan
from .update import update
from .main_validation import validate
from .qualify import native_parity,deployed_parity

def execution_plan():
    p=json.loads((BASE/'main_execution_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['experiment_plan_sha256']==plan()['identity_sha256']
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    return p

def location(arm,target):return BASE/'main_outputs'/f'{arm}_to{target:05d}_attempt0'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS,required=True);parser.add_argument('--target',type=int,required=True);args=parser.parse_args()
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=execution_plan();assert args.target in p['targets']
    admission=json.loads((BASE/'qualification_verified.json').read_text());assert admission['status']=='completed'
    assert admission['plan_sha256']==p['experiment_plan_sha256'] and sha(BASE/'qualification_verified.json')==p['qualification_verification_sha256']
    targets=p['targets'];position=targets.index(args.target);start=targets[position-1] if position else 0
    out=location(args.arm,args.target);assert not out.exists();out.mkdir(parents=True)
    safe_storage.BASE=BASE;safe_storage.storage_check(1_000_000_000)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    runtime=Runtime(out,args.arm);initial=fingerprint(runtime.model)
    assert initial==admission['common_initial_trainables_sha256']
    opt=optimizer(runtime);train,val=Windows('train'),Windows('validation')
    anchor=tensor_digest(runtime.model.anchor_readout);weight=p['alignment_weight']
    snapshot(out,dict(sources=p['sources']))
    status=dict(status='running',GPU_job=__import__('os').environ['SLURM_JOB_ID'],arm=args.arm,start=start,target=args.target,updates=start,main_plan_sha256=p['identity_sha256'])
    write(out/'status.json',status)
    if start:
        previous=json.loads((BASE/f'{args.arm}_{start}_verified.json').read_text());assert previous['status']=='completed'
        assert sha(previous['checkpoint'])==previous['checkpoint_sha256']
        state=load(previous['checkpoint'],runtime,opt);assert state['step']==start
        train.coverage=set(state['coverage']['windows']);train.episodes_used=set(state['coverage']['episodes'])
        write(out/'resume_origin.json',dict(checkpoint=previous['checkpoint'],checkpoint_sha256=previous['checkpoint_sha256'],step=start))
    else:write(out/'native_C0_parity.json',native_parity(runtime,train.get(0)))
    reference=[json.loads(s) for s in (BASE/'qualification_attempt0'/args.arm/'updates.jsonl').read_text().splitlines()]
    fields=['sample','action_loss','representation_loss','video_loss','grad_norm','alignment_weight']
    for i in range(start,args.target+1):
        if i==start or i==args.target or i%p['validation_every']==0:
            measured=validate(runtime,val,p['validation_indices']);write(out/f'validation_{i:05d}.json',measured)
            with (out/'validation_curve.jsonl').open('a') as f:f.write(json.dumps(dict(step=i,**{k:v for k,v in measured.items() if k!='samples'}))+'\n')
        if i==args.target:break
        row=update(runtime,train,train.get(i),i,opt,weight,diagnostic=i==start)
        if not start and i<16:
            assert {k:row[k] for k in fields}=={k:reference[i][k] for k in fields},('qualified prefix mismatch',args.arm,i)
            if i==15:write(out/'positive16_prefix_exact.json',dict(passed=True,independent_C0=True))
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (i+1)%100==0:
            status['updates']=i+1;write(out/'status.json',status);print(args.arm,i+1,row['action_loss'],row['representation_loss'],flush=True)
        if (i+1)%1000==0 or i+1==args.target:
            safe_storage.storage_check(500_000_000);save(out/'latest.pt',runtime,opt,i+1,train.coverage_report())
    coverage=train.coverage_report()
    restored=restore_test(runtime,train,train.get(args.target),args.target,opt,weight,out/'latest.pt',update)
    validation_teacher_cost=runtime.validation_teacher.cost() if hasattr(runtime,'validation_teacher') else None
    if hasattr(runtime,'validation_teacher'):del runtime.validation_teacher
    deployed=deployed_parity(runtime,val.get(0)['current'])
    assert anchor==tensor_digest(runtime.model.anchor_readout)
    proof=dict(status='completed',utc=now(),GPU_job=status['GPU_job'],arm=args.arm,start=start,target=args.target,
        main_plan_sha256=p['identity_sha256'],checkpoint=str((out/'latest.pt').resolve()),checkpoint_sha256=sha(out/'latest.pt'),
        restoration=restored,deployment=deployed,coverage=coverage,frozen_readout_unchanged=True,
        initial_trainables_sha256=initial,teacher_cost=runtime.teacher.cost() if runtime.teacher else None,
        validation_only_teacher_cost=validation_teacher_cost,
        alignment_weight=weight,innovation_weight=0,new_rollouts=0)
    write(out/'GPU_completed.json',proof);status.update(status='completed',updates=args.target);write(out/'status.json',status)
if __name__=='__main__':main()
