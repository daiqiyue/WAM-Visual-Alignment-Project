"""Use the frozen DINO localization residual as a bounded native wrist key bias."""

from contextlib import contextmanager
from math import log

import torch


@contextmanager
def wrist_bias(policy, offsets):
    assert offsets.shape == (196,) and offsets.isfinite().all()
    stages = []
    if not torch.count_nonzero(offsets):
        yield stages
        return
    blocks = policy.model.action_model.native.model.transformer_blocks

    def change(module,args,kwargs,original,index):
        hidden, = args
        memory = kwargs["encoder_hidden_states"]
        assert memory.shape[1] == 784 and kwargs.get("attention_mask") is None
        assert not module.training and not module.norm_cross
        neutral = memory.new_zeros((memory.shape[0],1,784))
        mask = neutral.clone()
        mask.reshape(memory.shape[0],1,2,14,2,14)[:,:,0,:,1,:] = offsets.to(mask.dtype).reshape(14,14)
        ref = module.processor(module,hidden,**dict(kwargs,attention_mask=neutral))
        alt = module.processor(module,hidden,**dict(kwargs,attention_mask=mask))
        stages.append(index)
        return (original.float() + (alt.float()-ref.float())).to(original.dtype)

    handles = []
    try:
        for index in range(8):
            attn = blocks[2*index].attn1
            assert attn.processor.__class__.__name__ == "AttnProcessor2_0"
            handles.append(attn.register_forward_hook(lambda m,a,k,y,i=index:change(m,a,k,y,i),with_kwargs=True))
        yield stages
        assert stages == list(range(8))*4
    finally:
        for handle in handles:
            handle.remove()


def offsets(score,reference_scale):
    assert score.shape==(196,) and reference_scale>0
    # A clean-fit scale fixes the calibration. The largest difference between
    # two wrist key offsets is at most log(2), across any input frame.
    feature = (score-score.mean())/reference_scale
    return (log(2)/2)*torch.tanh(feature)
