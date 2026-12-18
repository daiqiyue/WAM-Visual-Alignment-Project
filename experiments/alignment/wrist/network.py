"""Wrist policy. Keep native cross-attention and route eight residual memories."""
from collections import OrderedDict
from contextlib import contextmanager
import numpy as np
import torch
from torch import nn
from v3.runtime import V3Runtime

LAYERS = (0, 4, 8, 12, 15, 19, 23, 27)

class MultiLayerActionHead(nn.Module):
    def __init__(self, native, bridge):
        super().__init__()
        self.native = native
        self.bridge = bridge
        self._memories = None
        self.routing_trace = []
        self._handles = []
        assert native.model.config.interleave_self_attention
        assert len(native.model.transformer_blocks) == 16
        for j in range(8):
            def route(module, args, kwargs, index=j):
                assert self._memories is not None, 'Missing explicit multi-depth context'
                memory = self._memories[index]
                original = kwargs['encoder_hidden_states']
                assert memory.shape == original.shape
                kwargs['encoder_hidden_states'] = memory
                self.routing_trace.append(index)
                return args, kwargs
            handle = native.model.transformer_blocks[2*j].register_forward_pre_hook(route, with_kwargs=True)
            self._handles.append(handle)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @contextmanager
    def routed(self, memories):
        assert self._memories is None and len(memories) == 8
        self._memories = memories
        self.routing_trace = []
        try:
            yield
        finally:
            self._memories = None

    def forward(self, memories, actions, mask, state, repeats=4):
        context = [m.repeat(repeats, 1, 1) for m in memories]
        with self.routed(context):
            return self.native(context[0], actions.repeat(repeats, 1, 1),
                               mask.repeat(repeats, 1, 1), state.repeat(repeats, 1, 1))


class ResidualBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,128),
            nn.SiLU(),nn.Linear(128,2048)) for _ in LAYERS])
        for module in self.adapters:
            nn.init.zeros_(module[-1].weight);nn.init.zeros_(module[-1].bias)

    def forward(self,features):
        base=features[17]
        return [base+module(features[layer].float()).to(base.dtype)
                for layer,module in zip(LAYERS,self.adapters)]


class WarmHead(MultiLayerActionHead):
    @torch.no_grad()
    def predict_action(self,memories,state):
        dtype=self.native.dtype
        with self.routed([m.to(dtype) for m in memories]):
            return self.native.predict_action(memories[0].to(dtype),state.to(dtype))


class WristRuntime(V3Runtime):
    def __init__(self, out):
        # Select the original video and action LoRA paths, without an AGRA projector.
        super().__init__(out, "agra_cosmos", action_update="lora", seed=0)
        self.mode = "warm_baseline"
        self.reference_cache = OrderedDict()
        self.teacher = None
        self.required_layers = tuple(sorted(set(LAYERS) | {17}))
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(7000)
            torch.cuda.manual_seed_all(7000)
            self.model.action_model = WarmHead(self.model.action_model, ResidualBridge().cuda())

    def action_conditioning_pass(self, current, seed, layers=None):
        # Public input is CurrentObservation only; no item/teacher/future is accepted.
        return super().action_conditioning_pass(current,seed,layers or self.required_layers)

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

    @torch.no_grad()
    def predict_action(self,current,seed):
        self.model.eval()
        features,_ = self.action_conditioning_pass(current,seed)
        memories = self.memories(features,current)
        state = np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                normalized = self.model.action_model.predict_action(memories,torch.from_numpy(state).cuda().float())
        normalized = normalized[0,:,:7].float().cpu().numpy()
        normalized=np.clip(normalized,-1,1);normalized[:,6]=np.where(normalized[:,6]<.5,0,1)
        lo,hi=np.array(self.adapter.stats['min']),np.array(self.adapter.stats['max'])
        return np.where(self.adapter.stats.get('mask',np.ones_like(lo,dtype=bool)), .5*(normalized+1)*(hi-lo)+lo, normalized)


    def train_mode(self):
        self.model.eval()
        self.model.action_model.train()
        self.e.transformer.train(self.video_trainable)
        if hasattr(self.model,'svam_fusion'):
            self.model.svam_fusion.train()
        if hasattr(self.model,'alignment_projector'):
            self.model.alignment_projector.train()
