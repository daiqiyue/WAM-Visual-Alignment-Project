"""Retain actual frozen-key outputs from one native action-loss forward.

The actor receives exactly its original memory. No projection replay, policy
parameter, RNG call, persistent hook, or teacher input is introduced here.
"""
from contextlib import contextmanager
import torch
from v103_action_key_relation.capture import projections


@contextmanager
def actual_keys(head, repeats=4):
    assert head.native.model.config.interleave_self_attention
    modules = {i: module for (i, kind), module in projections(head).items() if kind == 'k'}
    assert set(modules) == set(range(8)) and repeats == 4
    assert all(not any(p.requires_grad for p in m.parameters()) for m in modules.values())
    records, handles = {}, []
    try:
        for index, module in modules.items():
            def hook(module, args, output, index=index):
                assert index not in records, 'Only one action FM forward may occupy this capture'
                memory = args[0]
                assert memory.ndim == output.ndim == 3
                assert memory.shape[0] == repeats and memory.shape[1] == 784
                assert output.shape[:2] == memory.shape[:2]
                assert all(torch.equal(memory[0], x) for x in memory[1:])
                assert all(torch.equal(output[0], x) for x in output[1:])
                records[index] = dict(memory=memory, output=output)
            handles.append(module.register_forward_hook(hook))
        yield records
    finally:
        for handle in handles:
            handle.remove()
    assert set(records) == set(range(8)), 'Missing an actual native cross-attention reader'


def first_repeat(records):
    assert set(records) == set(range(8))
    return {index: row['output'][:1] for index, row in records.items()}
