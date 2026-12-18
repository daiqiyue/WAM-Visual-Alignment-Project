"""Reduce the attention odds for the clean-fitted wrist workspace keys."""

from contextlib import contextmanager, ExitStack
from math import log

import torch


WEIGHT = .5
READERS = list(range(8))


@contextmanager
def workspace_attention(agent, selected, factor=WEIGHT):
    assert selected.shape==(784,) and selected.dtype==torch.bool and 0 < factor <= 1
    grid=selected.reshape(2,14,2,14)
    assert not grid[1].any() and not grid[:,:,0].any()
    blocks=agent.model.action_model.native.model.transformer_blocks
    order, counts = [], []
    number=int(selected.sum())

    def add(_module,args,kwargs,reader):
        memory=kwargs["encoder_hidden_states"]
        assert memory.ndim==3 and memory.shape[1]==784 and memory.device==selected.device
        assert kwargs.get("attention_mask") is None
        mask=memory.new_zeros((memory.shape[0],1,784))
        mask[:,:,selected]=log(factor)
        order.append(reader)
        if reader==7:
            counts.append(number*8 if factor!=1 else 0)
        return args,dict(kwargs,attention_mask=mask)

    with ExitStack() as stack:
        for i in READERS:
            attention=blocks[2*i].attn1
            assert attention.processor.__class__.__name__=="AttnProcessor2_0" and not attention.norm_cross
            hook=attention.register_forward_pre_hook(lambda m,args,kw,j=i:add(m,args,kw,j),with_kwargs=True)
            stack.callback(hook.remove)
        yield counts
    assert order==READERS*4 and len(counts)==4
