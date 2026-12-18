"""Detached gradient algebra; undefined cosine remains unavailable."""
import math
import torch

def add(*groups):
    assert groups and all(len(g)==len(groups[0]) for g in groups)
    result=[]
    for values in zip(*groups):
        present=[v.detach() for v in values if v is not None]
        result.append(sum(present) if present else None)
    return tuple(result)

def statistics(reference,auxiliary,indices=None):
    assert len(reference)==len(auxiliary)
    if indices is None:indices=range(len(reference))
    a2=b2=dot=0.
    for i in indices:
        a,b=reference[i],auxiliary[i]
        if a is not None:
            assert torch.isfinite(a).all();a=a.detach().double();a2+=float(a.square().sum())
        if b is not None:
            assert torch.isfinite(b).all();b=b.detach().double();b2+=float(b.square().sum())
        if a is not None and b is not None:dot+=float((a*b).sum())
    an,bn=math.sqrt(a2),math.sqrt(b2)
    cosine=dot/(an*bn) if an>0 and bn>0 else None
    assert cosine is None or -1.000001<=cosine<=1.000001
    return dict(reference_norm=an,auxiliary_norm=bn,dot=dot,cosine=cosine,
        auxiliary_to_reference_ratio=bn/an if an>0 else None,
        negative_dot=dot<0 if an>0 and bn>0 else None,
        norm_accumulation='FP64 sum of detached gradients; not exact training clip rounding')

def importance(gradients):
    from v23.importance import normalize
    result={k:[] for k in ['uniform','global','time_balanced']}
    for g in gradients:
        assert g.shape==(1,784,2048)
        r=g.detach().float().square().mean(-1).sqrt();mean=r.mean()
        if float(mean)==0:w=torch.ones_like(r)
        else:
            bounded=(r/mean.clamp_min(1e-12)).clamp(.1,10.)
            w=bounded/bounded.mean()
        result['uniform'].append(torch.ones_like(r));result['global'].append(w)
        result['time_balanced'].append(normalize(r))
    return result
