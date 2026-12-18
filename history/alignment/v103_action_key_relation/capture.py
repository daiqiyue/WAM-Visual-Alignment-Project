"""Observe real K/V calls without changing inputs, outputs, positions, or RNG."""
from contextlib import contextmanager
import torch
from v6.checkpoint import rng
from v34.verify_training import same_values


def projections(head):
    assert len(head.native.model.transformer_blocks) == 16
    return {(layer, kind): getattr(head.native.model.transformer_blocks[2 * layer].attn1, 'to_' + kind)
            for layer in range(8) for kind in ['k', 'v']}


@contextmanager
def observe(head):
    records = {key: [] for key in projections(head)}
    handles = []
    try:
        for key, module in projections(head).items():
            def hook(module, args, output, key=key):
                assert args[0].shape[-2:] == (784, 2048)
                assert output.shape[:-1] == args[0].shape[:-1]
                records[key].append((args[0], output.detach()))
            handles.append(module.register_forward_hook(hook))
        yield records
    finally:
        for handle in handles:
            handle.remove()


def replay(head, records):
    """The auxiliary path reuses exactly the linear map and input actually read.

    Values are checked against the real forward. No teacher target is accepted
    by this function. The returned graph can reach the original video/bridge.
    """
    output = {}
    before = rng()
    modules = projections(head)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for key, rows in records.items():
            assert len(rows) == 1, (key, len(rows))
            memory, actual = rows[0]
            assert memory.shape[0] == 4 and all(torch.equal(memory[0], x) for x in memory[1:])
            value = modules[key](memory)
            assert torch.equal(value.detach(), actual), key
            assert all(torch.equal(value[0], x) for x in value[1:])
            if key[1] == 'k':
                assert not any(p.requires_grad for p in modules[key].parameters())
            output[key] = value[:1]
    assert same_values(before, rng())
    return output
