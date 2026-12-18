"""No parameters, teacher input to actor, or action-attention intervention.

Cosmos tokens are T=2,H=14,W=28, where the two views occupy columns,
not contiguous flattened camera blocks. Teacher fields cover a central
256/292 crop. Sample the native field at the actual teacher pooled centers.
The mapping aligns nominal grid centers, not exact receptive-field extents.
"""
import torch
from torch.nn import functional as F


def native_fields(memory):
    assert memory.ndim == 3 and memory.shape[1] == 784
    b, _, d = memory.shape
    x = memory.float().reshape(b, 2, 14, 2, 14, d)
    x = x.permute(0, 1, 3, 5, 2, 4).reshape(b*4, d, 14, 14)
    u = (18 + 256 * (torch.arange(8, device=x.device).float()+.5)/8)/292
    # Fixed separable bilinear weights equal align_corners=False sampling.
    # CUDA grid_sample backward is nondeterministic; matmul keeps the existing
    # deterministic training contract and needs no atomic scatter operations.
    source = torch.arange(14, device=x.device).float()
    weights = (1-(u[:,None]*14-.5-source[None]).abs()).clamp_min(0)
    sampled = torch.matmul(torch.matmul(weights, x), weights.T)
    return sampled.permute(0, 2, 3, 1).reshape(b, 2, 2, 64, d)


def centered_unit(field):
    return F.normalize(field.float()-field.float().mean(-2, keepdim=True), dim=-1, eps=1e-6)


def relations(current, future):
    assert current.shape == future.shape and current.ndim == 4
    return centered_unit(current) @ centered_unit(future).transpose(-1, -2)


def bidirectional_KL(student, teacher, temperature=.1):
    assert student.shape == teacher.shape and temperature > 0
    assert student.shape[-2:] == (64, 64)
    target = teacher.detach().float()
    values = []
    for a, b in [(student.float(), target), (student.float().transpose(-1,-2), target.transpose(-1,-2))]:
        logp = F.log_softmax(a/temperature, -1)
        logt = F.log_softmax(b/temperature, -1)
        values.append((logt.exp()*(logt-logp)).sum(-1).mean())
    return torch.stack(values).mean()


def temporal_loss(memory, current_teacher, near_teacher, valid):
    """Per-example valid near groups only; every future teacher tensor detached."""
    fields = native_fields(memory)
    assert current_teacher.shape[:3] == near_teacher.shape[:3] == fields[:,0].shape[:3]
    keep = valid.reshape(-1).bool()
    if not keep.any():
        return memory.float().sum()*0
    student = relations(fields[keep,0], fields[keep,1])
    teacher = relations(current_teacher[keep].detach(), near_teacher[keep].detach())
    return bidirectional_KL(student, teacher)
