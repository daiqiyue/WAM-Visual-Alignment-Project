"""Reversible byte-plane layout only; no tensor-value or precision conversion."""

from dataclasses import dataclass

import torch


@dataclass
class TensorBytes:
    dtype: torch.dtype
    shape: tuple
    planes: torch.Tensor


def encode(value):
    if isinstance(value, torch.Tensor):
        assert value.device.type == 'cpu' and value.layout == torch.strided
        raw = value.detach().contiguous().reshape(-1).view(torch.uint8)
        planes = raw.reshape(-1,value.element_size()).T.contiguous()
        return TensorBytes(value.dtype,tuple(value.shape),planes)
    if isinstance(value, dict):
        return {k:encode(v) for k,v in value.items()}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, tuple):
        return tuple(encode(v) for v in value)
    return value


def decode(value):
    if isinstance(value, TensorBytes):
        raw = value.planes.T.contiguous().reshape(-1)
        return raw.view(value.dtype).reshape(value.shape).clone()
    if isinstance(value, dict):
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    if isinstance(value, tuple):
        return tuple(decode(v) for v in value)
    return value
