"""Exact nonzero optimizer checkpoint and terminal inference-only checkpoints."""
import copy
from pathlib import Path
import torch
from v33.common import ROOT,sha
from v6.checkpoint import rng,restore_rng
from v83_policy_head_integration.checkpoint import named_trainables,optimizer_names


def cpu_copy(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu_copy(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_copy(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu_copy(v) for v in x)
    return copy.deepcopy(x)


def payload(rt,opt,step,coverage,p,include_optimizer=True):
    return dict(version='v84_head_fit_v1',initialization=copy.deepcopy(rt.initialization),
                plan_sha256=p['identity_sha256'],sources=p['sources'],step=int(step),coverage=copy.deepcopy(coverage),
                parameters={n:q.detach().cpu().clone() for n,q in named_trainables(rt).items()},
                optimizer=cpu_copy(opt.state_dict()) if include_optimizer else None,
                optimizer_parameter_names=optimizer_names(rt,opt),rng=cpu_copy(rng()),
                exact_training_resume_available=bool(include_optimizer),
                role='nonzero optimizer diagnostic checkpoint' if include_optimizer else 'terminal diagnostic inference checkpoint; no optimizer moments')


def load(path,rt,p,opt=None):
    x=torch.load(path,map_location='cpu',weights_only=False)
    assert x['version']=='v84_head_fit_v1' and x['plan_sha256']==p['identity_sha256']
    assert x['sources']==p['sources'] and x['initialization']==rt.initialization
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    own=named_trainables(rt);assert set(own)==set(x['parameters'])
    if opt is not None:
        assert x['exact_training_resume_available'] and x['optimizer'] is not None,'Terminal checkpoint cannot restore optimizer'
        assert optimizer_names(rt,opt)==x['optimizer_parameter_names']
    for name,q in own.items():
        value=x['parameters'][name]
        assert value.dtype==q.dtype and value.shape==q.shape and torch.isfinite(value).all(),name
    with torch.no_grad():
        for name,q in own.items():q.copy_(x['parameters'][name])
    if opt is not None:opt.load_state_dict(x['optimizer']);restore_rng(x['rng'])
    return x


def save(path,rt,opt,step,coverage,p,include_optimizer):
    path=Path(path);assert not path.exists()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial');assert not temp.exists()
    x=payload(rt,opt,step,coverage,p,include_optimizer)
    torch.save(x,temp);size=temp.stat().st_size;temp.replace(path)
    return dict(path=str(path),bytes=size,sha256=sha(path),exact_training_resume_available=include_optimizer)
