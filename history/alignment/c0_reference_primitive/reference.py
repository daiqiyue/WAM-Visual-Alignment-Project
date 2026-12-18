"""Frozen parameter reference without duplicating the fixed base model.

All parameters outside the captured trainable set MUST remain fixed. A full
policy integration must separately qualify mutable non-tensor runtime state,
input isolation, output equivalence and actual GPU recovery. This primitive
alone does not establish any of those properties for Cosmos.
"""
from contextlib import contextmanager
import random

import numpy as np
import torch


@contextmanager
def preserve_rng(devices=()):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(devices)):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class FrozenParameterReference:
    def __init__(self, module, *, devices=()):
        self.module = module
        self.devices = tuple(devices)
        self.parameters = {
            name: value.detach().clone()
            for name, value in module.named_parameters() if value.requires_grad
        }
        if not self.parameters:
            raise ValueError('No trainable parameters to capture')
        if any(v.dtype != torch.float32 for v in self.parameters.values()):
            raise ValueError('This experiment requires original FP32 trainable state')
        self.buffers = {name: value.detach().clone() for name, value in module.named_buffers()}
        self.parameter_elements = sum(v.numel() for v in self.parameters.values())

    def __call__(self, *args, **kwargs):
        # Fresh small state prevents in-place operations from changing the fixed
        # reference. All uncaptured base weights are shared and must stay fixed.
        parameters = {name: value.clone() for name, value in self.parameters.items()}
        buffers = {name: value.clone() for name, value in self.buffers.items()}
        with preserve_rng(self.devices), torch.no_grad():
            return torch.func.functional_call(
                self.module, (parameters, buffers), args, kwargs,
                tie_weights=True, strict=False)
