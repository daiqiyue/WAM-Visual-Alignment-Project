"""Warm-start residual multi-depth experiment; separate from the scratch-head run."""
from collections import OrderedDict
from pathlib import Path
import hashlib
import torch
from torch import nn
from v3.runtime import V3Runtime
from v6.runtime import Runtime,write
from v6.readout import LAYERS,tensor_digest
from v6.teachers import PatchTeacher
from .readout import ResidualBridge,WarmHead

BASE=Path(__file__).resolve().parent

class WarmRuntime(Runtime):
    def __init__(self,out,mode,seed=0,inference=False):
        V3Runtime.__init__(self,out,'agra_cosmos',action_update='lora',seed=seed)
        self.mode=mode;self.reference_cache=OrderedDict();self.teacher=None
        self.required_layers=tuple(sorted(set(LAYERS)|{17}))
        native=self.model.action_model
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(7000+seed);torch.cuda.manual_seed_all(7000+seed)
            self.model.action_model=WarmHead(native,ResidualBridge().cuda())
        self.initial_head_sha256=tensor_digest(self.model.action_model)
        if mode!='warm_baseline':
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(7100+seed)
                self.model.alignment_projector=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,768)).cuda()
            if not inference:self.teacher=PatchTeacher('theia' if mode=='warm_theia' else 'dinov2')
        self.initialization=dict(mode=mode,seed=seed,C0=self.c0['identity_sha256'],
            initial_action_and_bridge_sha256=self.initial_head_sha256,
            action_parameters=sum(p.numel() for p in self.model.action_model.parameters()),
            action_trainable_parameters=sum(p.numel() for p in self.model.action_model.parameters() if p.requires_grad),
            action_original_base_frozen=True,action_dtype='nativeBF16',
            sources={name:hashlib.sha256((BASE/name).read_bytes()).hexdigest()
                     for name in ['runtime.py','readout.py','train.py']})
        write(Path(out)/'initialization.json',self.initialization)

    def memories(self,features,current):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.action_model.bridge(features)

    def action_loss(self,memories,item):
        dtype=self.model.action_model.native.dtype
        actions=torch.from_numpy(item['actions'])[None].cuda().to(dtype)
        state=torch.from_numpy(item['state'])[None].cuda().to(dtype)
        mask=torch.from_numpy(item['action_mask'])[None].cuda().float()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.action_model(memories,actions,mask,state,
                repeats=int(self.adapter.config.trainer.repeated_diffusion_steps))
