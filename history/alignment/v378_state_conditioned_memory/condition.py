"""Predict a task's clean spatial feature centre from the current robot state."""

import numpy as np
import torch

from v375_current_spatial_envelope import spatial
from v376_spatial_band_causality.probe import packed, with_current


MODES = 12
RIDGE = 1.0


def encode(pose):
    return torch.stack((pose.sin(), pose.cos()), dim=-1).flatten(-2)


def distances(a, b):
    return (a[..., None, :] - b).square().mean(-1)


def landmarks(poses, count):
    index = int(poses.square().mean(-1).argmin())
    selected = [index]
    shortest = distances(poses, poses[index:index + 1]).squeeze(-1)
    while len(selected) < count:
        index = int(shortest.argmax())
        if float(shortest[index]) <= 1e-8:
            break
        selected.append(index)
        shortest = torch.minimum(shortest, distances(poses, poses[index:index + 1]).squeeze(-1))
    assert len(selected) >= 2
    return poses[selected]


def design(pose, centers, bandwidth):
    affinity = (-distances(pose, centers) / bandwidth).exp()
    return torch.cat((torch.ones_like(affinity[..., :1]), affinity), dim=-1)


def predict(row, proprio):
    pose = (encode(proprio) - row["pose_mean"]) / row["pose_scale"]
    matrix = design(pose, row["landmarks"], row["bandwidth"])
    projected = (matrix @ row["weights"].flatten(1)).reshape(pose.shape[:-1] + row["bias"].shape)
    nearest = distances(pose, row["fit_poses"]).min(-1).values.sqrt()
    return projected + row["bias"], nearest


def fit(poses, train, held_poses, held):
    """Inputs are fit windows and distinct calibration episodes from original clean."""
    raw = encode(poses)
    mean = raw.mean(0)
    scale = raw.std(0, unbiased=False).clamp_min(.05)
    p = (raw - mean) / scale
    c = (encode(held_poses) - mean) / scale
    centers = landmarks(p, MODES)
    pairwise = distances(centers, centers)
    pairwise.fill_diagonal_(float("inf"))
    bandwidth = pairwise.min(-1).values.sort().values[(len(centers) - 1)//2].clamp_min(.05)
    x = design(p, centers, bandwidth)
    regularizer = torch.eye(x.shape[-1], device=x.device) * RIDGE
    regularizer[0, 0] = 0
    weights = torch.linalg.solve(x.T @ x + regularizer, x.T) @ train.flatten(1)
    weights = weights.reshape((-1,) + train.shape[1:])
    residual = train - (x @ weights.flatten(1)).reshape(train.shape)
    held_pred = design(c, centers, bandwidth) @ weights.flatten(1)
    bias, spread, limit = spatial.estimate(residual, held - held_pred.reshape(held.shape))
    support = distances(c, p).min(-1).values.sqrt().max(1).values
    support_limit = torch.quantile(support, .95, interpolation="higher")
    return dict(weights=weights, pose_mean=mean, pose_scale=scale, landmarks=centers,
                bandwidth=bandwidth, fit_poses=p, bias=bias, spread=spread, limit=limit,
                support_limit=support_limit)


def apply(memory, basis, row, proprio, coefficients=None):
    pose = torch.as_tensor(proprio, dtype=torch.float32, device=basis.device)
    center, distance = predict(row, pose)
    supported = bool(distance <= row["support_limit"])
    if not supported:
        return memory, 0, center, float(distance), False
    coefficients = spatial.project(memory, basis) if coefficients is None else coefficients
    radius = spatial.distance(coefficients, center, row["spread"])
    limit = row["limit"]
    n = int((radius > limit).sum())
    if not n:
        return memory, n, center, float(distance), True
    fraction = (limit / radius.clamp_min(1e-8)).clamp(max=1)
    delta = basis @ ((fraction[..., None, None] - 1) * (coefficients - center))
    indices = spatial.POSITIONS.to(basis.device).reshape(-1)
    adjusted = with_current(memory, packed(memory, indices) + delta, indices)
    return adjusted, n, center, float(distance), True


def array_dict(bank):
    fields = dict(instructions=np.array(list(bank)))
    for i, row in enumerate(bank.values()):
        fields.update({f"{i}_{key}": value.cpu().numpy() for key, value in row.items()})
    return fields


def load(path, device):
    with np.load(path, allow_pickle=False) as data:
        labels = data["instructions"].tolist()
        bank = {label: {} for label in labels}
        for k in data.files:
            if k != "instructions":
                i, key = k.split("_", 1)
                bank[labels[int(i)]][key] = torch.as_tensor(data[k], device=device)
    return bank


def fixture():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(378)
    pose = torch.rand((36, 5), generator=rng)
    cal = torch.rand((7, 3, 5), generator=rng)
    directions = torch.randn((5, 2*2*8*16), generator=rng)
    field = lambda p: (p.sin() @ directions).reshape(p.shape[:-1] + (2, 2, 8, 16))
    model = fit(pose, field(pose), cal, field(cal))
    actual, _ = predict(model, cal)
    assert (actual - field(cal)).square().mean() < (field(pose).mean(0) - field(cal)).square().mean()
    basis = spatial.basis("cpu")
    memory = [torch.ones((1, 784, 2048), dtype=torch.bfloat16) for _ in range(8)]
    width = (8, 2, 8, 2048)
    stub = dict(model, bias=torch.full(width, 0.), weights=torch.zeros((len(model["weights"]),) + width),
                spread=torch.ones(width), limit=torch.zeros(8, 2), support_limit=torch.tensor(0.))
    same, count, _, _, supported = apply(memory, basis, stub, cal[0, 0])
    assert same is memory and not supported and count == 0
    stub.update(bias=torch.ones(width), support_limit=torch.tensor(1e6))
    result, count, _, _, supported = apply(memory, basis, stub, cal[0, 0])
    assert supported and count == 16 and not torch.equal(memory[0][:, :392], result[0][:, :392])
    assert all(torch.equal(a[:, 392:], b[:, 392:]) for a, b in zip(memory, result, strict=True))
