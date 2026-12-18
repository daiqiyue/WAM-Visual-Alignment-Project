"""Native-memory teacher anchoring. Teacher/readout never enters action input."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from v7.runtime import WarmRuntime
from v70_native_alignment.recovery_det_v1.spatial import native_teacher_field
from v67_arps.teacher import Teacher
from v33.common import ROOT, SHARED, sha, digest

BASE=ROOT/'alignment/v72_native_anchor'
ARMS=('none','current','future')

def plan():
    p=json.loads((BASE/'experiment_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    assert sha(p['readout'])==p['readout_sha256']
    return p

class FrozenReadout(nn.Module):
    def __init__(self,path):
        super().__init__()
        self.norm=nn.LayerNorm(2048,elementwise_affine=False)
        self.linear=nn.Linear(2048,1024)
        payload=torch.load(path,map_location='cpu',weights_only=False)
        assert payload['fit_windows']==512 and len(payload['fit_episodes'])==308
        self.load_state_dict(payload['state_dict'],strict=True)
        self.eval().requires_grad_(False)
    def forward(self,memory):
        # Sampling is deterministic FP32; policy memory itself is unchanged.
        return self.linear(self.norm(native_teacher_field(memory)))

def labels(current,future,valid,arm):
    assert arm in ('current','future')
    target=torch.stack([current,current if arm=='current' else future[:,0]],dim=1)
    eligible=torch.stack([torch.ones_like(valid[:,0]),valid[:,0]],dim=1)
    return target,eligible

def field_loss(prediction,target,eligible):
    # Index before arithmetic: unavailable future labels can contain NaNs.
    p,y=prediction[eligible].float(),target[eligible].float()
    assert p.numel()>0 and torch.isfinite(p).all() and torch.isfinite(y).all()
    return F.smooth_l1_loss(p,y)+(1-F.cosine_similarity(p,y,dim=-1)).mean()

class Runtime(WarmRuntime):
    def __init__(self,out,arm,seed=0,inference=False):
        assert arm in ARMS
        p=plan()
        super().__init__(out,'warm_baseline',seed,inference=True)
        self.arm=arm;self.mode='native_anchor_'+arm
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.model.anchor_readout=FrozenReadout(p['readout']).cuda()
        self.teacher=None if inference or arm=='none' else Teacher()
        self.initialization.update(mode=self.mode,arm=arm,experiment_plan_sha256=p['identity_sha256'],
            anchor_sha256=p['readout_sha256'],anchor_frozen=True,
            policy_memory='native H17 all784 plus zero-initialized original8 residual readers',
            supervision='all eight actual action memories, fixed semantic readout',
            teacher_in_action_input=False,innovation_weight=0)

    def representation_loss(self,memories,targets):
        if self.arm=='none':return memories[0].float().sum()*0,{}
        current,future,valid,meta=targets
        target,eligible=labels(current,future,valid,self.arm)
        losses=[];readouts=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for memory in memories:
                pred=self.model.anchor_readout(memory)
                losses.append(field_loss(pred,target,eligible))
                readouts.append(float(F.cosine_similarity(pred[eligible].float(),target[eligible].float(),dim=-1).mean().detach()))
        return torch.stack(losses).mean(),dict(cosine_by_action_reader=readouts,valid=eligible[0].tolist(),target_metadata=meta)

    def action_and_representation(self,features,item,targets):
        memories=self.memories(features,item['current'])
        action=self.action_loss(memories,item)
        rep,details=self.representation_loss(memories,targets)
        return action,rep,details,memories

def optimizer(runtime):
    # Same established native warm baseline: no newly replaced action head.
    return torch.optim.AdamW([p for p in runtime.model.parameters() if p.requires_grad],
        lr=1e-5,betas=(.9,.95),weight_decay=1e-8)

