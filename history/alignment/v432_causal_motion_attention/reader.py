"""Reweight spatial reads within the current exterior camera while preserving its mass."""

from contextlib import contextmanager

from . import motion


def external_indices(device):
    import torch

    return torch.arange(784, device=device).reshape(2, 14, 2, 14)[0, :, 0, :].flatten()


@contextmanager
def applied(runtime, offsets):
    import torch
    from v263_wrist_mass_preserving.attention import residual

    assert offsets.shape == (196,) and offsets.isfinite().all()
    calls = []
    if not torch.count_nonzero(offsets):
        yield calls
        return
    chosen = external_indices(offsets.device)
    blocks = runtime.model.action_model.native.model.transformer_blocks

    def add(module, args, kwargs, original, index):
        hidden, = args
        assert kwargs.get('attention_mask') is None
        delta = residual(module, hidden, kwargs['encoder_hidden_states'], offsets, chosen)
        assert delta.shape == original.shape
        calls.append(index)
        return (original.float() + delta).to(original.dtype)

    handles = []
    try:
        for i in range(8):
            attn = blocks[2 * i].attn1
            assert attn.processor.__class__.__name__ == 'AttnProcessor2_0'
            handles.append(attn.register_forward_hook(lambda m, a, k, y, i=i: add(m, a, k, y, i), with_kwargs=True))
        yield calls
        assert calls == list(range(8)) * 4
    finally:
        for handle in handles:
            handle.remove()


def fixture():
    import torch
    from v263_wrist_mass_preserving.attention import local_probabilities, wrist_indices

    motion.fixture()
    index = external_indices('cpu')
    assert (index < 392).all() and len(index) == len(index.unique()) == 196
    wrist = wrist_indices('cpu')
    assert torch.equal(torch.sort(torch.cat([index, wrist])).values, torch.arange(392))
    logits = torch.linspace(-2, 1, 784)[None, None, None]
    offsets = torch.linspace(0, motion.LOG_ODDS, 196)
    old, new = local_probabilities(logits, index, offsets)
    torch.testing.assert_close(old.sum(dim=-1), new.sum(dim=-1), atol=1e-7, rtol=0)
    filtered = logits.softmax(dim=-1)
    before = filtered.clone()
    filtered[..., index] = new
    assert torch.equal(filtered[..., wrist], before[..., wrist])
    assert torch.equal(filtered[..., 392:], before[..., 392:])
