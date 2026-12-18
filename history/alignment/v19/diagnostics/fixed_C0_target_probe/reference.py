"""CurrentObservation -> fixed base-C0 H17; does not accept a training window."""
from contextlib import contextmanager
import numpy as np
import torch
from src.runtime import LoRALinear
from wrappers.models import CurrentObservation
from v6.checkpoint import rng, restore_rng


def same_rng(a, b):
    return (a['python'] == b['python'] and a['numpy'][0] == b['numpy'][0]
            and np.array_equal(a['numpy'][1], b['numpy'][1])
            and a['numpy'][2:] == b['numpy'][2:] and torch.equal(a['torch'], b['torch'])
            and len(a['cuda']) == len(b['cuda'])
            and all(torch.equal(x, y) for x, y in zip(a['cuda'], b['cuda'])))


@contextmanager
def c0_video_context(runtime):
    """Temporarily use frozen base projections, then restore the same objects."""
    before = rng()
    flags = [(m, m.training) for m in runtime.model.modules()]
    wrappers = []
    for name in runtime.lora_names:
        parent_name, leaf = name.rsplit('.', 1)
        parent = runtime.e.transformer.get_submodule(parent_name)
        wrapper = getattr(parent, leaf)
        assert isinstance(wrapper, LoRALinear)
        assert not any(p.requires_grad for p in wrapper.base.parameters())
        wrappers.append((parent, leaf, wrapper))
    assert len(wrappers) == 112
    replaced = []
    try:
        runtime.e.transformer.eval()
        for parent, leaf, wrapper in wrappers:
            setattr(parent, leaf, wrapper.base)
            replaced.append((parent, leaf, wrapper))
        yield
    finally:
        for parent, leaf, wrapper in reversed(replaced):
            setattr(parent, leaf, wrapper)
        for module, flag in flags:
            module.training = flag
        restore_rng(before)


@torch.no_grad()
def current_c0_H17(runtime, current, seed):
    assert isinstance(current, CurrentObservation), 'Only typed CURRENT observation is accepted'
    with c0_video_context(runtime):
        features, mapping = runtime.action_conditioning_pass(current, seed, layers=(17,))
        value = features[17].detach()
        assert value.shape == (1, 784, 2048) and not value.requires_grad
        assert not mapping['GT_future_in_condition']
        return value

