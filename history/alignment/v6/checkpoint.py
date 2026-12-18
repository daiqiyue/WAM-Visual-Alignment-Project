"""Exact trainable-state/optimizer/RNG restore, with source and input contracts."""
import hashlib
from pathlib import Path
import random
import numpy as np
import torch
from .storage import checkpoint_destination,link_checkpoint

BASE=Path(__file__).resolve().parent

def source_identity():
    names=['runtime.py','readout.py','teachers.py','data.py','checkpoint.py','storage.py','train.py']
    return {name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in names}

def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])

def save(path,runtime,optimizer,step,coverage):
    parameters={n:p.detach().cpu().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
    payload=dict(initialization=runtime.initialization,sources=source_identity(),
                 parameters=parameters,optimizer=optimizer.state_dict(),rng=rng(),step=step,coverage=coverage)
    path=Path(path);target=checkpoint_destination(path)
    temp=target.with_suffix('.partial');torch.save(payload,temp);temp.replace(target)
    link_checkpoint(path,target)
    return target.stat().st_size

def load(path,runtime,optimizer=None):
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['initialization']==runtime.initialization
    assert state['sources']==source_identity(),'Use exact source snapshot to resume'
    own={n:p for n,p in runtime.model.named_parameters() if p.requires_grad}
    assert set(own)==set(state['parameters'])
    with torch.no_grad():
        for name,value in state['parameters'].items():own[name].copy_(value)
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer']);restore_rng(state['rng'])
    return state
