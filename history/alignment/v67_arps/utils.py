"""Complete trainable-state evidence and native teacher-free sampler checks."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from v6.checkpoint import save,load,rng
from v34.verify_training import same_values
from v36.qualify_training import cpu_copy
from .common import ROOT,SHARED,write

def fingerprint(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:h.update(name.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def optimizer(runtime):
    fresh=[];lora=[]
    for name,p in runtime.model.named_parameters():
        if p.requires_grad:(lora if 'lora_A' in name or 'lora_B' in name else fresh).append(p)
    assert fresh and lora
    return torch.optim.AdamW([dict(params=fresh,lr=1e-4,name='new_state_and_supervision'),dict(params=lora,lr=1e-5,name='native_video_action_LoRA')],betas=(.9,.95),weight_decay=1e-8)

def snapshot(out,identity):
    for relative in identity['sources']:
        src=ROOT/relative;dst=out/'source_snapshot'/relative;dst.parent.mkdir(parents=True,exist_ok=True)
        if src.resolve().is_relative_to(SHARED.resolve()):dst.symlink_to(src.resolve())
        else:dst.write_bytes(src.read_bytes())

def restore_test(runtime,data,item,index,opt,weight,path,update):
    expected=update(runtime,data,item,index,opt,weight)
    a=dict(parameters={n:p.detach().cpu().clone() for n,p in runtime.model.named_parameters() if p.requires_grad},optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(rng()))
    load(path,runtime,opt)
    actual=update(runtime,data,item,index,opt,weight)
    b=dict(parameters={n:p.detach().cpu().clone() for n,p in runtime.model.named_parameters() if p.requires_grad},optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(rng()))
    assert same_values(a,b),'Full state/optimizer/RNG replay mismatch'
    for name in ['sample','action_loss','representation_loss','video_loss','grad_norm']:assert expected[name]==actual[name],name
    load(path,runtime,opt)
    return dict(passed=True,all_trainable_tensors=len(a['parameters']),parameters_optimizer_RNG_nextupdate_exact=True)

def sampler_test(runtime,current):
    teacher,heads=runtime.teacher,runtime.model.state_heads
    runtime.model.eval();a=runtime.predict_action(current,81)
    runtime.teacher=None;del runtime.model.state_heads
    try:
        b=runtime.predict_action(current,81)
        assert np.array_equal(a,b) and a.shape==(8,7) and np.isfinite(a).all()
        assert runtime.model.action_model.routing_trace==list(range(8))*4
    finally:runtime.teacher=teacher;runtime.model.state_heads=heads
    return dict(passed=True,teacher_and_supervision_heads_removed_exact=True,physical_action_shape=list(a.shape),
        native8_routes_4_steps=True,teacher_not_in_input=True)
