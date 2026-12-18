"""Align within-view relative patch differences in the real current action memory."""

import torch
from torch.nn import functional as F

from v114_dino_spatial_relation.objective import camera_time_groups


OFFSETS = (1, 3)


def profiles(grid):
    """One normalized patch-difference map per offset and direction."""
    assert grid.ndim >= 4 and grid.shape[-3:-1] == (14, 14)
    grid = grid.float()
    maps = []
    for offset in OFFSETS:
        for delta in (grid[..., offset:, :, :] - grid[..., :-offset, :, :],
                      grid[..., :, offset:, :] - grid[..., :, :-offset, :]):
            energy = delta.square().mean(dim=-1)
            scale = energy.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            maps.append((energy / scale + 1e-3).log())
    return tuple(maps)


def spatial_loss(memories, teacher):
    assert len(memories) == 8 and all(m.shape == (1,784,2048) for m in memories)
    assert len(teacher) == 2 * len(OFFSETS)
    grid = camera_time_groups(torch.cat(memories),14)[:,0].reshape(8,2,14,14,2048)
    predicted = profiles(grid)
    terms = [F.smooth_l1_loss(x, target.detach().expand_as(x), reduction="none").mean(dim=(-2,-1))
             for x, target in zip(predicted, teacher, strict=True)]
    per_reader_view = torch.stack(terms).mean(dim=0)
    return per_reader_view.mean(), per_reader_view


def gradient_support(values):
    counts = []
    for grad in values:
        assert grad is not None and grad.shape == (1,784,2048) and torch.isfinite(grad).all()
        grouped = camera_time_groups(grad)[0]
        assert not torch.count_nonzero(grouped[1])
        counts.append([int(x.ne(0).any(dim=-1).sum()) for x in grouped[0]])
    assert len(counts)==8 and all(min(x)>0 for x in counts)
    return counts
