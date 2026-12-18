"""Explicit head scope, unchanged non-head learning rates and clean windows."""
import json
import hashlib
import random
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,SHARED,sha,digest,write
from v6.readout import tensor_digest
from v67_arps.runtime import Runtime as StateRuntime
from v72_native_anchor.core import Runtime as NativeRuntime
from v82_action_head_contract.head import FP32MasterNative
from v83_policy_head_integration.integration import upgrade
from v83_policy_head_integration.checkpoint import optimizer_names

BASE=ROOT/'alignment/v84_head_fit'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v84_head_fit'
INTERFACES=('learned32','native784_residual8')
SCOPES=('reference_lora','reference_full','random_full')


def plan():
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    return p


def seed_all():
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)


def parameter_groups(runtime,interface):
    """Keep v67 state LR1e-4, v72 bridge LR1e-5; native/video LR1e-5."""
    assert interface in INTERFACES
    groups={'native_head':[],'video_LoRA':[],'state_and_supervision' if interface=='learned32' else 'bridge':[]}
    video_ids={id(p) for p in runtime.e.transformer.parameters() if p.requires_grad}
    for name,param in runtime.model.named_parameters():
        if not param.requires_grad:continue
        if name.startswith('action_model.native.'):
            group='native_head'
        elif id(param) in video_ids:
            assert 'lora_A' in name or 'lora_B' in name,name
            group='video_LoRA'
        elif interface=='learned32':
            assert name.startswith(('action_model.predictor.','action_model.memory_projection.','state_heads.')),name
            group='state_and_supervision'
        else:
            assert name.startswith('action_model.bridge.'),name
            group='bridge'
        assert param.dtype==torch.float32,(name,param.dtype)
        groups[group].append((name,param))
    assert all(groups.values())
    return [dict(name=label,params=[p for _,p in items],
                 parameter_names=[n for n,_ in items],
                 lr=1e-4 if label=='state_and_supervision' else 1e-5)
            for label,items in groups.items()]


def make_optimizer(runtime,interface):
    raw=parameter_groups(runtime,interface)
    report=[dict(name=g['name'],lr=g['lr'],parameter_names=g['parameter_names'],
                 parameters=sum(p.numel() for p in g['params'])) for g in raw]
    opt=torch.optim.AdamW([{k:v for k,v in g.items() if k!='parameter_names'} for g in raw],
                          betas=(.9,.95),weight_decay=1e-8)
    assert optimizer_names(runtime,opt)==[g['parameter_names'] for g in report]
    return opt,report


def build(out,interface,scope,p):
    assert interface in INTERFACES and scope in SCOPES
    seed_all()
    cls=StateRuntime if interface=='learned32' else NativeRuntime
    rt=cls(Path(out)/'runtime',arm='none',seed=0,inference=True)
    reference_native=tensor_digest(rt.model.action_model.native)
    if scope!='reference_lora':
        upgrade(rt,initialization='reference' if scope=='reference_full' else 'random',
                head_seed=p['head_seed'],output=out)
        assert isinstance(rt.model.action_model.native,FP32MasterNative)
    opt,groups=make_optimizer(rt,interface)
    wanted=475136 if scope=='reference_lora' else 163548680
    assert groups[0]['parameters']==wanted
    rt.initialization=dict(version='v84_clean_head_fit',base_initialization=rt.initialization,
        experiment_plan_sha256=p['identity_sha256'],interface=interface,head_scope=scope,
        common_reference_native_sha256=reference_native,head_seed=p['head_seed'],
        optimizer_groups=groups,optimizer_betas=[.9,.95],optimizer_weight_decay=1e-8,
        gradient_clip_norm=1.0,losses=['action_FM','original_video_FM'],
        auxiliary_alignment=False,teacher_in_input=False,augmentation=False,innovation_weight=0,
        role='bounded clean-only fitting diagnostic; never OOD checkpoint selection')
    write(Path(out)/'initialization.json',rt.initialization)
    return rt,opt


def action_loss(rt,features,item,interface):
    if interface=='learned32':
        loss,_=rt.action_loss(features,item)
        return loss
    return rt.action_loss(rt.memories(features,item['current']),item)


def non_head_fingerprint(runtime):
    h=hashlib.sha256()
    for name,param in runtime.model.named_parameters():
        if param.requires_grad and not name.startswith('action_model.native.'):
            h.update(name.encode());h.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
