"""Condition independent spatial-band bounds on the observed robot state."""

import math

import numpy as np
import torch

from v375_current_spatial_envelope import spatial
from v376_spatial_band_causality.probe import packed, with_current
from v378_state_conditioned_memory import condition


BANDS = (slice(0, 1), slice(1, 9), slice(9, 25))
FREQUENCIES = [(0, 0), *spatial.MODES,
               *((y, x) for y in range(5) for x in range(5) if max(y, x) >= 3)]


def basis(device):
    loc = (torch.arange(14, device=device, dtype=torch.float32) + .5)[:, None]
    freq = torch.arange(5, device=device, dtype=torch.float32)[None]
    axis = (loc * freq * (math.pi / 14)).cos()
    axis *= torch.tensor([1., 2.**.5, 2.**.5, 2.**.5, 2.**.5], device=device) / 14**.5
    return torch.stack([(axis[:, y, None] * axis[None, :, x]).reshape(-1) for y, x in FREQUENCIES], dim=1)


def band_distance(residual, scale):
    return torch.stack([spatial.distance(residual[..., select, :], 0, scale[..., select, :])
                        for select in BANDS], dim=-1)


def fit(poses, train, held_poses, held):
    """Fit source episode statistics. Calibration episodes provide only bounds."""
    raw = condition.encode(poses)
    mean, scale = raw.mean(0), raw.std(0, unbiased=False).clamp_min(.05)
    x, c = (raw-mean)/scale, (condition.encode(held_poses)-mean)/scale
    nodes = condition.landmarks(x, condition.MODES)
    gaps = condition.distances(nodes, nodes)
    gaps.fill_diagonal_(float("inf"))
    bandwidth = gaps.min(-1).values.sort().values[(len(nodes)-1)//2].clamp_min(.05)
    features = condition.design(x, nodes, bandwidth)
    reg = torch.eye(features.shape[-1], device=x.device) * condition.RIDGE
    reg[0, 0] = 0
    matrix = torch.linalg.solve(features.T @ features + reg, features.T) @ train.flatten(1)
    residuals = train - (features @ matrix).reshape(train.shape)
    q = torch.tensor([.25, .5, .75], device=x.device)
    quartiles = torch.stack([torch.quantile(reader,q,dim=0) for reader in residuals.unbind(1)], dim=1)
    lo, bias, hi = quartiles.unbind(0)
    spread = hi - lo
    floor_values = []
    for band in BANDS:
        ranked = spread[..., band, :].flatten(-2).sort(-1).values
        floor_values.append((ranked[..., (ranked.shape[-1]-1)//2,None,None] * .1 + 1e-3).expand_as(spread[...,band,:]))
    spread = spread.maximum(torch.cat(floor_values, dim=-2))
    val_residuals = held - (condition.design(c, nodes, bandwidth) @ matrix).reshape(held.shape) - bias
    maxima = band_distance(val_residuals, spread).max(1).values
    limit = torch.quantile(maxima, .95, dim=0, interpolation="higher")
    support = condition.distances(c,x).min(-1).values.sqrt().max(1).values
    support_limit = torch.quantile(support,.95,interpolation="higher")
    row = dict(weights=matrix.reshape((-1,) + train.shape[1:]), pose_mean=mean, pose_scale=scale,
               landmarks=nodes, bandwidth=bandwidth, fit_poses=x, bias=bias, spread=spread,
               limit=limit, support_limit=support_limit)
    assert all(torch.isfinite(values).all() for values in row.values())
    assert (limit>0).all() and support_limit>0
    return row


def transform(memory, modes, coeff, row, proprio, bands=(0, 1, 2), readers=tuple(range(8))):
    pose = torch.as_tensor(proprio, dtype=torch.float32, device=modes.device)
    center, distance = condition.predict(row, pose)
    support = bool(distance <= row["support_limit"])
    if not support:
        return memory, [0,0,0], False
    gap = coeff-center
    fractions = (row["limit"]/band_distance(gap,row["spread"]).clamp_min(1e-8)).clamp(max=1.)
    mask = torch.zeros_like(fractions,dtype=torch.bool)
    for band in bands:
        mask[list(readers),:,band] = True
    active = (fractions<1)&mask
    counts = active.sum((0,1)).tolist()
    if not any(counts):
        return memory, counts, True
    delta = torch.cat([torch.where(active[...,b,None,None], fractions[...,b,None,None]-1, 0)
                       * gap[...,sel,:] for b,sel in enumerate(BANDS)],dim=-2)
    indices = spatial.POSITIONS.to(modes.device).reshape(-1)
    updated = with_current(memory, packed(memory,indices) + modes @ delta,indices)
    return updated,counts,True


def fixture():
    torch.set_num_threads(1)
    modes = basis("cpu")
    torch.testing.assert_close(modes[:,1:9],spatial.basis("cpu"),atol=1e-7,rtol=0)
    torch.testing.assert_close(modes.T @ modes,torch.eye(25),atol=2e-6,rtol=0)
    generator = torch.Generator().manual_seed(380)
    shape = (2,2,25,8)
    states = torch.randn((24,4),generator=generator)
    val = torch.randn((6,4,4),generator=generator)
    labels = torch.randn((24,*shape),generator=generator)
    val_labels = torch.randn((6,4,*shape),generator=generator)
    assert fit(states,labels,val,val_labels)["limit"].shape == (2,2,3)
    memory = [torch.full((1,784,2048),.25,dtype=torch.bfloat16) for _ in range(8)]
    coeff = spatial.project(memory,modes)
    full_shape = (8,2,25,2048)
    row = dict(pose_mean=torch.zeros(8),pose_scale=torch.ones(8),landmarks=torch.zeros(1,8),
               bandwidth=torch.tensor(1.),weights=torch.zeros(2,*full_shape),bias=torch.zeros(full_shape),
               fit_poses=torch.zeros(1,8),support_limit=torch.tensor(2.),spread=torch.ones(full_shape),
               limit=torch.full((8,2,3),.1))
    actual,counts,supported = transform(memory,modes,coeff,row,np.zeros(4),bands=(0,),readers=(0,1))
    assert supported and counts==[4,0,0]
    assert all(torch.equal(a[:,392:],b[:,392:]) for a,b in zip(memory,actual,strict=True))
    assert all(torch.equal(memory[i],actual[i]) for i in range(2,8))
    change = spatial.project(actual,modes)-coeff
    assert change[:2,:,:1,:].abs().max()>1.
    assert change[...,1:,:].abs().max()<1e-5
