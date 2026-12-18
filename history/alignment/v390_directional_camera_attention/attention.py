"""Attenuate external-to-wrist attention in two native video blocks."""

from contextlib import contextmanager
from math import log1p

import torch


BLOCKS = (16, 17)
FRACTIONS = (0.10, 0.25, 0.50)
ARM = 'external_to_current_wrist'


def layout(device):
    indices = torch.arange(784, device=device).reshape(2, 14, 2, 14)
    return indices[0, :, 1, :].flatten(), indices[:, :, 0, :].flatten()


def bias_from_layout(query, key, fraction, dtype):
    bias = torch.zeros((784, 784), device=query.device, dtype=dtype)
    bias[query[:, None], key[None, :]] = log1p(-fraction)
    return bias[None, None]


@contextmanager
def attenuate(transformer, fraction, trace=None):
    if fraction == 0:
        yield
        return
    assert fraction in FRACTIONS
    bias = {}
    handles = []

    def restricted(module, args, kwargs, original):
        assert len(args) == 1 and set(kwargs) == {'image_rotary_emb'}
        hidden = args[0]
        assert hidden.shape[1:] == original.shape[1:] == (784, 2048)
        key = (hidden.device, original.dtype)
        if key not in bias:
            query_rows, external = layout(hidden.device)
            bias[key] = (query_rows, bias_from_layout(query_rows, external, fraction, original.dtype))
        query_rows, mask = bias[key]
        # Keep native kernel output on every unselected query at this block's actual input.
        edited = module.forward(hidden, attention_mask=mask, **kwargs)
        if trace is not None:
            trace.append((float((original[:, query_rows].float() - edited[:, query_rows].float()).square().mean().sqrt()),
                          bool(torch.isfinite(edited[:, query_rows]).all())))
        return original.clone().index_copy_(1, query_rows, edited.index_select(1, query_rows))

    try:
        for index in BLOCKS:
            attn = transformer.transformer_blocks[index].attn1
            assert type(attn.processor).__name__ == 'CosmosAttnProcessor2_0'
            handles.append(attn.register_forward_hook(restricted, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


def fixture():
    query, key = layout('cpu')
    assert len(query) == 196 and len(key) == 392
    q0 = query.tolist()
    k0 = key.tolist()
    assert set(q0).isdisjoint(k0) and q0[0] == 14 and q0[-1] == 391
    assert k0[0] == 0 and k0[-1] == 769
    mask = bias_from_layout(query, key, .50, torch.float32)
    assert int(torch.count_nonzero(mask)) == 196 * 392
    assert torch.all(mask[0, 0, query[:, None], key[None, :]] == log1p(-.50))
    # On equal logits an external key has exactly half the relative probability.
    values = torch.zeros(1, 1, 784, 4)
    values[:, :, key, 0] = 1
    logits = torch.zeros_like(values)
    output = torch.nn.functional.scaled_dot_product_attention(logits, logits, values, attn_mask=mask)
    torch.testing.assert_close(output[0, 0, query, 0], torch.full((196,), 1 / 3))
    torch.testing.assert_close(output[0, 0, key, 0], torch.full((392,), 1 / 2))
