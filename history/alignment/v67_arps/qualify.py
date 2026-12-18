"""Full pretrained C0, real sixteen updates and exact complete state restoration."""
import argparse,json,os,random
import numpy as np
import torch
from v6.data import Windows
from v6.checkpoint import save
from v6.storage import checkpoint_destination
from v34 import safe_storage
from .common import BASE,allocation,plan,sources,location,now,write,sha,ARMS
from .runtime import Runtime
from .update import update,validate
from .utils import optimizer,fingerprint,restore_test,sampler_test,snapshot

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args()
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    identity=plan();sources(identity);cal=json.loads((BASE/'calibration_completed.json').read_text());assert cal['plan_sha256']==identity['identity_sha256']
    weight=cal['alignment_weight'];out=location(a.arm,16,True);assert not out.exists();out.mkdir(parents=True)
    safe_storage.BASE=BASE;safe_storage.storage_check(1_000_000_000)
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);random.seed(0);np.random.seed(0)
    write(out/'status.json',dict(status='running',stage='C0_loading',GPU_job=os.environ['SLURM_JOB_ID']))
    runtime=Runtime(out,a.arm);initial=fingerprint(runtime.model);snapshot(out,identity);opt=optimizer(runtime)
    train,val=Windows('train'),Windows('validation');indices=[0,1,14,15,28,29,40,41,56,57,72,73,84,85,94,95,112,113,126,127]
    # Observe original action positions without prepending predictive queries.
    positions=[]
    def position_check(module,args):
        assert torch.equal(args[0],torch.arange(8,device=args[0].device));positions.append(True)
    handle=runtime.model.action_model.native.position_embedding.register_forward_pre_hook(position_check)
    rows=[];validations=[]
    for step in range(17):
        if step in [0,8,16]:
            value=validate(runtime,val,indices);write(out/f'validation_{step:05d}.json',value);validations.append(dict(step=step,**{k:v for k,v in value.items() if k!='samples'}))
        if step<16:
            row=update(runtime,train,train.get(step),step,opt,weight,diagnostic=(step==0));rows.append(row)
            with (out/'updates.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    safe_storage.storage_check(500_000_000);save(out/'latest.pt',runtime,opt,16,train.coverage_report())
    restored=restore_test(runtime,train,train.get(16),16,opt,weight,out/'latest.pt',update)
    sampled=sampler_test(runtime,val.get(0)['current']);handle.remove()
    assert positions
    cost=runtime.teacher.cost() if runtime.teacher else dict(actual_encoded_clips=0,loss_only=True)
    write(out/'GPU_completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],arm=a.arm,
        plan_sha256=identity['identity_sha256'],initial_all_trainables_sha256=initial,
        checkpoint=str(checkpoint_destination(out/'latest.pt')),checkpoint_sha256=sha(out/'latest.pt'),
        restoration=restored,sampler=sampled,action_positions_unchanged=True,teacher_cost=cost,
        validation=validations,new_policy_updates=16,new_rollouts=0,alignment_weight=weight,innovation_weight=0))
    write(out/'status.json',dict(status='completed',updates=16,GPU_job=os.environ['SLURM_JOB_ID']))
    print('FullC0 qualification completed',a.arm,restored,sampled,flush=True)
if __name__=='__main__':main()
