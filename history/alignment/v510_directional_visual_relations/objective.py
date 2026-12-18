"""Match the change of directional visual relations between two observed states."""

import torch
from torch.nn.functional import log_softmax


def distance_rings(device):
    patch = torch.arange(64,device=device)
    coords = torch.stack((patch//8,patch%8),dim=-1)
    distance = (coords[:,None]-coords[None,:]).abs().amax(-1)
    return distance==torch.arange(8,device=device)[:,None,None]


def directional(matrix,rings):
    size = rings.sum(dim=-1).clamp_min(1)
    weights = rings.to(matrix.dtype)
    band_means = torch.einsum('...ij,kij->...ki',matrix,weights)/size
    return matrix-torch.einsum('...ki,kij->...ij',band_means,weights)


def temporal_direction_loss(student_delta,teacher_delta,temperature=.1):
    """Inputs are later minus earlier K/V readout relations, not video future-noise slots."""
    assert student_delta.shape==teacher_delta.shape and student_delta.shape[-2:]==(64,64)
    assert temperature>0
    student_delta = student_delta.float()
    teacher_delta = teacher_delta.detach().float()
    rings = distance_rings(student_delta.device)
    losses = []
    for student,teacher in ((student_delta,teacher_delta),(student_delta.mT,teacher_delta.mT)):
        log_s = log_softmax(directional(student,rings)/temperature,dim=-1)
        log_t = log_softmax(directional(teacher,rings)/temperature,dim=-1)
        losses.append((log_t.exp()*(log_t-log_s)).sum(-1).mean())
    return torch.stack(losses).mean()
