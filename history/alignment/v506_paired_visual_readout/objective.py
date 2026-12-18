"""Jointly supervise attention neighborhoods and the values they retrieve."""

import torch

from v97_temporal_correspondence.objective import bidirectional_KL, centered_unit


def readout_relation(keys, values, temperature=.1):
    """Rows describe each patch's retrieved value relative to all source values."""
    assert keys.shape[:-1]==values.shape[:-1] and keys.shape[-2]==64
    k, v = centered_unit(keys), centered_unit(values)
    neighborhoods = k @ k.transpose(-1,-2) / temperature
    eye = torch.eye(64,device=keys.device,dtype=torch.bool)
    weights = neighborhoods.masked_fill(eye,float('-inf')).softmax(-1)
    retrieved = centered_unit(weights @ v)
    return retrieved @ v.transpose(-1,-2)


def paired_loss(keys, values, teacher):
    with torch.no_grad():
        reference = readout_relation(teacher,teacher)
    return bidirectional_KL(readout_relation(keys,values),reference)


def nearest_controls(keys,values,teacher):
    order = torch.arange(64,device=keys.device).reshape(8,8).roll(4,dims=-1).flatten()
    take = lambda field: field.index_select(-2,order)
    return dict(aligned=paired_loss(keys,values,teacher), values_only_shift=paired_loss(keys,take(values),teacher),
                joint_reindex=paired_loss(take(keys),take(values),take(teacher)))


def fixture():
    rng = torch.Generator(device='cpu').manual_seed(506)
    teacher = torch.randn((1,2,64,24),generator=rng)
    keys = (teacher + .03*torch.randn(teacher.shape,generator=rng)).requires_grad_()
    values = (teacher + .03*torch.randn(teacher.shape,generator=rng)).requires_grad_()
    target = teacher.clone().requires_grad_()
    metrics = nearest_controls(keys,values,target)
    torch.testing.assert_close(metrics['aligned'],metrics['joint_reindex'],rtol=0,atol=2e-6)
    assert metrics['values_only_shift']>metrics['aligned']+.03
    k_grad,v_grad,t_grad = torch.autograd.grad(metrics['aligned'],(keys,values,target),allow_unused=True)
    assert t_grad is None and all(torch.isfinite(x).all() and x.norm()>0 for x in (k_grad,v_grad))
    return {key:float(x.detach()) for key,x in metrics.items()}
