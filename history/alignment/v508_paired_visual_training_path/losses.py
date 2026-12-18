"""Compute the joint target from the native action-training forward, without a new head."""

from contextlib import contextmanager

import torch

from v97_temporal_correspondence.objective import native_fields
from v103_action_key_relation.capture import projections
from v506_paired_visual_readout.objective import paired_loss


READERS = (4, 5, 6, 7)


@contextmanager
def capture(head):
    outputs = {}
    handles = []

    def save(key, args, output):
        assert key not in outputs and args[0].shape[-2:] == (784, 2048)
        assert output.ndim == 3 and output.shape[:2] == args[0].shape[:2]
        outputs[key] = output

    try:
        for key, layer in projections(head).items():
            if key[0] in READERS:
                handles.append(layer.register_forward_hook(lambda _, a, y, k=key: save(k,a,y)))
        yield outputs
    finally:
        for handle in handles:
            handle.remove()


def action_and_alignment(runtime, memories, item, teacher):
    if teacher is None:
        return runtime.action_loss(memories,item), None
    assert not teacher.requires_grad and teacher.shape == (1, 2, 64, 1024)
    with capture(runtime.model.action_model) as measured:
        action = runtime.action_loss(memories,item)
    assert set(measured) == {(i,name) for i in READERS for name in ('k','v')}
    repeats = int(runtime.adapter.config.trainer.repeated_diffusion_steps)
    losses = []
    for i in READERS:
        k,v = (measured[i,name] for name in ('k','v'))
        for features in (k,v):
            assert features.shape[0] == repeats
            assert all(torch.equal(features[0],copy) for copy in features[1:])
        losses.append(paired_loss(native_fields(k[:1])[:,0],native_fields(v[:1])[:,0],teacher))
    return action, torch.stack(losses).mean()
