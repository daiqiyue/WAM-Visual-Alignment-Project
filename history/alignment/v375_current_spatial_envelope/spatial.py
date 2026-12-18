"""Clean empirical bounds on coarse spatial contrast in frozen action memory."""

from math import pi

import torch


GRID = 14
MODES = [(y, x) for y in range(3) for x in range(3) if x or y]
POSITIONS = torch.arange(784).reshape(2, GRID, 2, GRID)[0].permute(1, 0, 2).reshape(2, -1)


def basis(device):
    px = torch.arange(GRID, device=device, dtype=torch.float32) + .5
    frequencies = torch.arange(3, device=device, dtype=torch.float32)
    matrix = (px[:, None] * frequencies[None, :] * (pi / GRID)).cos()
    matrix = matrix * torch.tensor([1., 2.**.5, 2.**.5], device=device) / GRID**.5
    return torch.stack([(matrix[:, y, None] * matrix[:, x]).reshape(-1) for y, x in MODES], dim=1)


def project(memory, modes):
    assert len(memory) == 8 and all(x.shape == (1, 784, 2048) for x in memory)
    idx = POSITIONS.to(modes.device).reshape(-1)
    current = torch.stack([x[0].index_select(0, idx) for x in memory]).float().reshape(8, 2, GRID**2, 2048)
    return modes.T @ current


def distance(x, center, scale):
    return ((x - center) / scale).square().mean(dim=(-2, -1)).sqrt()


def estimate(fit, calibration):
    """Fit channel scales then bound layer/view radius by held train episodes."""
    assert fit.ndim == 5 and calibration.ndim == 6 and calibration.shape[1] == 3
    q = torch.tensor([.25, .5, .75], device=fit.device)
    lower, center, upper = torch.stack([torch.quantile(layer,q,dim=0) for layer in fit.unbind(1)], dim=1)
    width = upper - lower
    ordered = width.flatten(-2).sort(dim=-1).values
    median_index = (ordered.shape[-1] - 1) // 2
    eps = ordered[...,median_index,None,None] * .1 + 1e-3
    scale = torch.maximum(width, eps)
    calibration_max = distance(calibration, center, scale).max(dim=1).values
    bound = torch.quantile(calibration_max, .95, dim=0, interpolation="higher")
    assert torch.isfinite(bound).all() and (bound > 0).all()
    return center, scale, bound


def bounded(memory, modes, bank):
    center, scale, limit = bank
    coeff = project(memory, modes)
    radius = distance(coeff, center, scale)
    active = radius > limit
    count = int(active.sum())
    if not count:
        return memory, count
    fraction = (limit / radius.clamp_min(1e-8)).clamp(max=1)
    delta = modes @ ((fraction[..., None, None] - 1) * (coeff - center))
    indices = POSITIONS.to(modes.device).reshape(-1)
    mixed = []
    for layer, change in zip(memory, delta, strict=True):
        corrected = layer[0].index_select(0, indices).float() + change.reshape(392, 2048)
        mixed.append(layer.clone().index_copy_(1, indices, corrected[None].to(layer.dtype)))
    return mixed, count
