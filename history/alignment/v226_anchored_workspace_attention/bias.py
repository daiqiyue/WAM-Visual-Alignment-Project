"""Anchor workspace attenuation to the output of the unmodified native attention call."""

from contextlib import contextmanager, ExitStack
from math import log

import torch

from v225_workspace_attention_bias.bias import READERS, WEIGHT


@contextmanager
def anchored_attention(agent, selected, factor=WEIGHT):
    assert selected.shape==(784,) and selected.dtype==torch.bool and 0 < factor <= 1
    grid=selected.reshape(2,14,2,14)
    assert not grid[1].any() and not grid[:,:,0].any()
    blocks=agent.model.action_model.native.model.transformer_blocks
    order, counts=[],[]
    n=int(selected.sum())

    def edit(module,args,kwargs,unmasked,reader):
        hidden,=args
        memory=kwargs["encoder_hidden_states"]
        assert not module.training and not module.norm_cross
        assert kwargs.get("attention_mask") is None and memory.shape[1]==784 and selected.device==memory.device
        neutral=memory.new_zeros((memory.shape[0],1,784))
        reference=module.processor(module,hidden,**dict(kwargs,attention_mask=neutral))
        if factor==1.:
            changed=reference
        else:
            offsets=neutral.clone()
            offsets[:,:,selected]=log(factor)
            changed=module.processor(module,hidden,**dict(kwargs,attention_mask=offsets))
        # Form the residual before adding the native result. The zero-bias
        # control is then exactly the native result even in reduced precision.
        residual=changed.float()-reference.float()
        out=(unmasked.float()+residual).to(unmasked.dtype)
        order.append(reader)
        if reader==7:
            counts.append(8*n if factor!=1. else 0)
        return out

    with ExitStack() as stack:
        for i in READERS:
            module=blocks[2*i].attn1
            assert module.processor.__class__.__name__=="AttnProcessor2_0"
            hook=module.register_forward_hook(lambda m,args,kw,out,j=i:edit(m,args,kw,out,j),with_kwargs=True)
            stack.callback(hook.remove)
        yield counts
    assert order==READERS*4 and len(counts)==4
