"""One read-only fullC0 gradient calibration; frozen coefficient reused across arms."""
import json,os,statistics
import torch
from v6.data import Windows
from v6.checkpoint import rng
from v34.verify_training import same_values
from v34 import safe_storage
from .common import BASE,allocation,plan,sources,now,write
from .runtime import Runtime
from .utils import fingerprint

def norm(gs):
    values=[g.float().square().sum() for g in gs if g is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.

def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    identity=plan();sources(identity);safe_storage.BASE=BASE;safe_storage.storage_check(1_000_000_000)
    out=BASE/'calibration_attempt0';assert not out.exists();out.mkdir()
    torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    runtime=Runtime(out,'future');before=fingerprint(runtime.model);data=Windows('train')
    policy=[p for n,p in runtime.model.named_parameters() if p.requires_grad and not n.startswith('state_heads.')]
    rows=[];ratios=[]
    for index in range(16):
        item=data.get(index);runtime.train_mode();saved=rng();targets=runtime.teacher.targets(item,data);assert same_values(saved,rng())
        features,mapping=runtime.action_conditioning_pass(item['current'],100000+index)
        torch.manual_seed(500000+index);torch.cuda.manual_seed_all(500000+index)
        action,states=runtime.action_loss(features,item);rep,_=runtime.representation_loss(states,targets)
        ag=torch.autograd.grad(action,policy,retain_graph=True,allow_unused=True)
        rg=torch.autograd.grad(rep,policy,allow_unused=True)
        rep_norm=norm(rg);del action,rep,states,features,targets
        if bool(item['future_valid'].all()):
            video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+index);vg=torch.autograd.grad(video,policy,allow_unused=True);del video
        else:vg=[None]*len(policy)
        combined=[None if a is None and v is None else a if v is None else v if a is None else a+v for a,v in zip(ag,vg)]
        primary=norm(combined)
        if rep_norm>0:ratios.append(primary/rep_norm)
        rows.append(dict(index=index,sample=item['key'],primary_policy_gradient=primary,representation_policy_gradient=rep_norm,mapping=mapping))
        del ag,rg,vg,combined
    assert len(ratios)>=8
    coefficient=.1*statistics.median(ratios);assert 1e-6<coefficient<100
    assert fingerprint(runtime.model)==before
    write(BASE/'calibration_completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=identity['identity_sha256'],alignment_weight=coefficient,target_gradient_ratio=.1,
        rule='0.1*median(action+video policygrad / (absolute+delta) policygrad);loss-onlyheads excluded;fixedallarms',
        windows=rows,all_trainable_parameters_unchanged=True,innovation_weight=0,new_policy_updates=0,new_rollouts=0))
    print('Actual fullC0 gradient calibration completed',coefficient,flush=True)
if __name__=='__main__':main()
