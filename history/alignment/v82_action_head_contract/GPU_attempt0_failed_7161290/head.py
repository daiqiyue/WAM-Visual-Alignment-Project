"""Full FP32 master parameters, original native computation and sampler dtypes.

Build before installing visual-memory routing hooks. This module does not load a
checkpoint, construct an optimizer, update a policy, or redefine an action loss.
"""
import copy
from collections import Counter

import torch
from torch import nn

from v66_arps.state import StateActionExpert
from v7.readout import WarmHead


class _NativeCall(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native

    def forward(self, operation, *args, **kwargs):
        if operation == 'loss':
            return self.native(*args, **kwargs)
        if operation == 'sample':
            return self.native.predict_action(*args, **kwargs)
        raise ValueError(operation)


class FP32MasterNative(nn.Module):
    """Native architecture with differentiable casts to its original dtypes.

FP32 LoRA matrices stay FP32; BF16 base weights, embeddings and normalizations
stay BF16 in the computation. Buffers retain their original values and dtypes.
The original forward/predict_action implementations run without modification.
"""
    def __init__(self, reference):
        super().__init__()
        if isinstance(reference, FP32MasterNative):
            raise ValueError('Do not wrap an existing master head twice')
        if any(m._forward_pre_hooks or m._forward_hooks for m in reference.modules()):
            raise ValueError('Build the head before installing memory-routing/observation hooks')
        self._compute_dtype = reference.dtype
        if self._compute_dtype != torch.bfloat16:
            raise ValueError('Expected the released BF16 native compute contract')
        self.dispatch = _NativeCall(copy.deepcopy(reference))
        parameters = list(self.dispatch.named_parameters(remove_duplicate=False))
        self._parameter_dtypes = {name:p.dtype for name,p in parameters}
        replacements = {}
        for name, parameter in parameters:
            if parameter.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError((name, parameter.dtype))
            if id(parameter) not in replacements:
                replacements[id(parameter)] = nn.Parameter(parameter.detach().float(), requires_grad=True)
            parent, leaf = name.rsplit('.', 1)
            setattr(self.dispatch.get_submodule(parent), leaf, replacements[id(parameter)])
        assert all(p.dtype == torch.float32 and p.requires_grad for p in self.parameters())

    @property
    def dtype(self):
        return self._compute_dtype

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def model(self):
        # Existing eight-depth routes hook these exact executing modules.
        return self.dispatch.native.model

    @property
    def config(self):
        return self.dispatch.native.config

    @property
    def full_config(self):
        return self.dispatch.native.full_config

    @property
    def action_dim(self):
        return self.dispatch.native.action_dim

    @property
    def action_horizon(self):
        return self.dispatch.native.action_horizon

    @property
    def num_inference_timesteps(self):
        return self.dispatch.native.num_inference_timesteps

    def _call(self, operation, args, kwargs):
        parameters = {name:p.to(self._parameter_dtypes[name])
                      for name,p in self.dispatch.named_parameters()}
        buffers = dict(self.dispatch.named_buffers())
        return torch.func.functional_call(self.dispatch, (parameters, buffers),
                                          (operation, *args), kwargs, strict=True)

    def _check(self, context, state):
        assert context.dtype == self.dtype, 'Keep native memory/noise precision explicit'
        assert state is None or state.dtype == self.dtype

    def forward(self, vl_embs, actions, action_mask, state=None, encoder_attention_mask=None):
        self._check(vl_embs, state)
        assert actions.dtype == self.dtype and action_mask.dtype == torch.float32
        return self._call('loss', (vl_embs, actions, action_mask, state),
                          dict(encoder_attention_mask=encoder_attention_mask))

    @torch.no_grad()
    def predict_action(self, vl_embs, state=None):
        self._check(vl_embs, state)
        return self._call('sample', (vl_embs, state), {})

    def contract(self):
        counts = Counter()
        for name, parameter in self.dispatch.named_parameters():
            counts[str(self._parameter_dtypes[name])] += parameter.numel()
        return dict(version=1, scope='full', master_dtype='torch.float32',
                    sampler_compute_dtype=str(self.dtype),
                    original_compute_parameter_numel_by_dtype=dict(counts),
                    parameters=sum(p.numel() for p in self.parameters()),
                    trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    native_forward_and_sampler_unchanged=True,
                    build_before_routing_hooks=True)


def fresh_native_like(reference, seed):
    """Fresh original architecture; preserve optional Q/V LoRA structure."""
    raw = reference.dispatch.native if isinstance(reference, FP32MasterNative) else reference
    device, dtype = next(reference.parameters()).device, reference.dtype
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        fresh = type(raw)(copy.deepcopy(raw.full_config)).to(device=device, dtype=dtype)
        # Reuse the reference's actual wrapper classes, not a new LoRA design.
        for name, template in raw.named_modules():
            if hasattr(template, 'lora_A') and hasattr(template, 'lora_B') and hasattr(template, 'base'):
                base = fresh.get_submodule(name)
                assert isinstance(base, nn.Linear)
                replacement = type(template)(base, rank=template.lora_A.shape[0])
                replacement.scale = template.scale
                parent, leaf = name.rsplit('.', 1)
                setattr(fresh.get_submodule(parent), leaf, replacement)
        assert set(dict(fresh.named_parameters())) == set(dict(raw.named_parameters()))
    return fresh


def build_native_head(reference, *, initialization, scope, seed=0):
    """Reference+LoRA, reference+full, or random+full; never freeze a fresh head."""
    assert initialization in ('reference', 'random') and scope in ('lora', 'full')
    if scope == 'lora':
        if initialization != 'reference' or isinstance(reference, FP32MasterNative):
            raise ValueError('A fresh action head requires full training')
        active = [(n,p) for n,p in reference.named_parameters() if p.requires_grad]
        assert active and all('lora_A' in n or 'lora_B' in n for n,p in active)
        return reference, dict(initialization='provided_reference', scope='lora',
                               trainable_parameters=sum(p.numel() for n,p in active),
                               sampler_compute_dtype=str(reference.dtype))
    native = reference if initialization == 'reference' else fresh_native_like(reference, seed)
    result = FP32MasterNative(native)
    contract = result.contract()
    contract.update(initialization='provided_reference' if initialization == 'reference' else 'random',
                    seed=None if initialization == 'reference' else seed)
    return result, contract


class ProtocolStateActionExpert(StateActionExpert):
    """Keep32-token computation unchanged when optimizer parameters are FP32."""
    def __init__(self, reference_expert, native):
        nn.Module.__init__(self)
        self.native = native
        self.predictor = reference_expert.predictor
        self.memory_projection = reference_expert.memory_projection
        self.routing_trace = []

    @property
    def dtype(self):
        return self.native.dtype

    def memory(self, features):
        states = self.predictor(features)
        context = self.memory_projection(states)
        return states, context.to(self.native.dtype)


class ProtocolMultiLayerHead(WarmHead):
    """Existing eight memory routes, with explicit native sampler precision."""
    @property
    def dtype(self):
        return self.native.dtype
