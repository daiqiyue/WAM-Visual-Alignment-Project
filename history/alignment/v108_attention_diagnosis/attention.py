"""Observe actual Q/K/V and SDPA outputs without replacing the attention processor."""
from contextlib import contextmanager
import math
import torch
from torch.nn import functional as F


@contextmanager
def capture(native):
    records = {i: {k:[] for k in ['q','k','v','out']} for i in range(8)}
    handles = []
    try:
        for i in range(8):
            attn = native.model.transformer_blocks[2*i].attn1
            assert attn.processor.__class__.__name__ == 'AttnProcessor2_0'
            assert attn.norm_q is None and attn.norm_k is None
            assert attn.group_norm is None and not attn.norm_cross
            for key in ['q','k','v']:
                def observe(module, args, result, row=records[i], key=key):
                    row[key].append(result.detach())
                handles.append(getattr(attn,'to_'+key).register_forward_hook(observe))
            def observe_out(module, args, row=records[i]):
                row['out'].append(args[0].detach())
            handles.append(attn.to_out[0].register_forward_pre_hook(observe_out))
        yield records
    finally:
        for handle in handles:
            handle.remove()


def rms(x):
    return x.float().square().mean().sqrt()


def summarize(q, k, v, actual_out, heads, route):
    b, nquery, width = q.shape
    assert b == 1 and nquery == 9 and k.shape == v.shape
    nk = k.shape[1]; dim = width//heads
    assert nk == (784 if route == 'native_dense784' else 32)
    qh = q.reshape(b,nquery,heads,dim).transpose(1,2)
    kh = k.reshape(b,nk,heads,dim).transpose(1,2)
    vh = v.reshape(b,nk,heads,dim).transpose(1,2)
    sdpa = F.scaled_dot_product_attention(qh,kh,vh,dropout_p=0.,is_causal=False)
    sdpa = sdpa.transpose(1,2).reshape(b,nquery,width).to(q.dtype)
    diff = sdpa.float()-actual_out.float()
    relative = float(diff.norm()/actual_out.float().norm().clamp_min(1e-20))
    assert relative <= .01, ('actual SDPA reproduction differs',relative)
    # FP32 diagnostic probabilities; they do not replace the production BF16
    # SDPA output. Exclude proprio query0 from the action-token statistics.
    logits = (qh.float() @ kh.float().transpose(-1,-2)) / math.sqrt(dim)
    logits = logits[:,:,1:]
    prob = logits.softmax(-1)
    entropy = -(prob*prob.clamp_min(1e-30).log()).sum(-1)
    values = vh.float()
    uniform = values.mean(-2,keepdim=True)
    center = values-uniform
    attended = prob@values
    result = dict(tokens=nk,action_queries=8,
        query_rms=float(rms(qh[:,:,1:])),key_rms=float(rms(kh)),value_rms=float(rms(vh)),
        centered_logit_std=float(logits.std(-1,unbiased=False).mean()),
        normalized_entropy=float((entropy/math.log(nk)).mean()),
        effective_token_fraction=float((entropy.exp()/nk).mean()),
        mean_max_probability=float(prob.max(-1).values.mean()),
        total_variation_from_uniform=float((.5*(prob-1/nk).abs().sum(-1)).mean()),
        centered_value_fraction=float(rms(center)/rms(values).clamp_min(1e-20)),
        attended_minus_uniform_value_fraction=float(rms(attended-uniform)/rms(values).clamp_min(1e-20)),
        observed_SDPA_relative_L2=relative,observed_SDPA_max_abs=float(diff.abs().max()))
    weights = prob.mean((0,1,2))
    if nk == 784:
        groups = weights.reshape(2,14,2,14).sum((1,3))
    else:
        groups = weights.reshape(2,2,8).sum(-1)
    result['time_camera_mass'] = groups.cpu().tolist()
    assert abs(float(groups.sum())-1) < 1e-5
    return result
