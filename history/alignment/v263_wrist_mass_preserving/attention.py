"""Move attention within the native current wrist without reallocating camera mass."""

from contextlib import contextmanager
from math import sqrt

import torch
from torch.nn import functional as F


def local_probabilities(logits, wrist, offsets):
    wrist_logits = logits.index_select(-1, wrist)
    mass = (torch.logsumexp(wrist_logits, -1) - torch.logsumexp(logits, -1)).exp().unsqueeze(-1)
    old = mass * wrist_logits.softmax(-1)
    new = mass * (wrist_logits + offsets).softmax(-1)
    return old, new


def projections(module, hidden, memory):
    assert hidden.ndim == memory.ndim == 3 and memory.shape[1] == 784
    assert not module.training and not module.norm_cross and module.spatial_norm is module.group_norm is None
    batch, heads = memory.shape[0], module.heads
    def split(tensor):
        return tensor.reshape(batch, -1, heads, tensor.shape[-1] // heads).transpose(1, 2)
    q = split(module.to_q(hidden))
    k = split(module.to_k(memory))
    v = split(module.to_v(memory))
    if module.norm_q is not None:
        q = module.norm_q(q)
    if module.norm_k is not None:
        k = module.norm_k(k)
    return q, k, v


def wrist_indices(device):
    return torch.arange(784, device=device).reshape(2, 14, 2, 14)[0, :, 1, :].flatten()


def residual(module, hidden, memory, offsets, wrist):
    q, k, v = projections(module, hidden, memory)
    projection = module.to_out[0]
    assert type(projection) is torch.nn.Linear and not module.to_out[1].training
    with torch.autocast(memory.device.type, enabled=False):
        logits = q.float() @ k.float().transpose(-1, -2) / sqrt(q.shape[-1])
        old, new = local_probabilities(logits, wrist, offsets.float())
        patch = (new - old) @ v.index_select(-2, wrist).float()
        patch = patch.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)
        # A difference of two projected outputs cancels the projection bias.
        return F.linear(patch, projection.weight.float()) / module.rescale_output_factor


@contextmanager
def wrist_attention(policy, offsets):
    assert offsets.shape == (196,) and offsets.isfinite().all()
    calls = []
    if not torch.count_nonzero(offsets):
        yield calls
        return
    wrist = wrist_indices(offsets.device)
    blocks = policy.model.action_model.native.model.transformer_blocks

    def add(module, args, kwargs, original, index):
        hidden, = args
        assert kwargs.get("attention_mask") is None
        delta = residual(module, hidden, kwargs["encoder_hidden_states"], offsets, wrist)
        assert delta.shape == original.shape
        calls.append(index)
        return (original.float() + delta).to(original.dtype)

    handles = []
    try:
        for i in range(8):
            attn = blocks[2 * i].attn1
            assert attn.processor.__class__.__name__ == "AttnProcessor2_0"
            handles.append(attn.register_forward_hook(lambda m, a, k, y, i=i: add(m, a, k, y, i), with_kwargs=True))
        yield calls
        assert calls == list(range(8)) * 4
    finally:
        for handle in handles:
            handle.remove()


def fixture():
    from diffusers.models.attention_processor import Attention, AttnProcessor2_0

    torch.manual_seed(263)
    module = Attention(query_dim=32, cross_attention_dim=48, heads=4, dim_head=8, out_bias=True,
                       processor=AttnProcessor2_0(), rescale_output_factor=2).eval()
    current, memory = torch.randn(2, 9, 32), torch.randn(2, 784, 48)
    index = wrist_indices(memory.device)
    offsets = torch.linspace(-.3, .3, len(index))
    q, k, v = projections(module, current, memory)
    logits = q @ k.transpose(-1, -2) / sqrt(8)
    prob = logits.softmax(-1)
    old, new = local_probabilities(logits, index, offsets)
    tuned = prob.clone()
    tuned[..., index] = new
    rest = torch.ones(784, dtype=torch.bool)
    rest[index] = False
    assert torch.equal(tuned[..., rest], prob[..., rest])
    torch.testing.assert_close(old, prob[..., index], atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(new.sum(-1), old.sum(-1), atol=1e-7, rtol=0)
    def direct(p):
        z = (p @ v).transpose(1, 2).reshape(2, 9, 32)
        return module.to_out[0](z) / 2
    expected = direct(tuned)
    orig = module(current, encoder_hidden_states=memory)
    actual = orig + residual(module, current, memory, offsets, index)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    assert torch.equal(residual(module, current, memory, torch.zeros_like(offsets), index), torch.zeros_like(actual))
    return dict(wrist_indices=196, unchanged_non_wrist=588, mass_error=float((new.sum(-1)-old.sum(-1)).abs().max()),
                processor_output_error=float((actual-expected).detach().abs().max()))
