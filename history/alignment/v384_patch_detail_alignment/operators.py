"""Clean-only, pose-conditioned bounds for localized fine spatial feature residuals."""

import torch

from v376_spatial_band_causality.probe import packed, with_current
from v378_state_conditioned_memory import condition


GRID = 14
TILES = 49
RANK = 16
SKETCH_COLUMNS = 32


def highpass(value, spatial):
    return value - spatial @ (spatial.T @ value)


def tiled(value):
    """Keep 2-by-2 neighborhoods separate in each 14-by-14 camera grid."""
    return value.unflatten(-2, (7, 2, 7, 2)).transpose(-4, -3).flatten(-5, -4).flatten(-3, -2)


def untiled(value):
    return value.unflatten(-3, (7, 7)).unflatten(-2, (2, 2)).transpose(-4, -3).flatten(-5, -2)


def sample_covariance(memory, spatial, indices, omega):
    residual = highpass(packed(memory, indices), spatial)
    variance = residual.square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    return residual.transpose(-2, -1) @ (residual @ omega) / variance


def axes_from_sketch(sketch):
    vectors, singular, _ = torch.linalg.svd(sketch, full_matrices=False)
    assert torch.isfinite(singular).all() and (singular[..., RANK-1] > 0).all()
    return vectors[..., :RANK].contiguous()


def coefficients(memory, spatial, indices, axes):
    return tiled(highpass(packed(memory, indices) @ axes, spatial))


def fit(pose_row, poses, train, calibration_poses, calibration):
    """Hold pose basis fixed; calibration episodes set per-tile clean limits."""
    keys = ("pose_mean", "pose_scale", "fit_poses", "landmarks", "bandwidth", "support_limit")
    row = {key: pose_row[key] for key in keys}
    mean, scale = row["pose_mean"], row["pose_scale"]
    features = condition.design((condition.encode(poses)-mean)/scale, row["landmarks"], row["bandwidth"])
    torch.testing.assert_close((condition.encode(poses)-mean)/scale, row["fit_poses"], rtol=0, atol=1e-6)
    ridge = torch.eye(features.shape[-1], device=train.device) * condition.RIDGE
    ridge[0, 0] = 0
    weights = torch.linalg.solve(features.T @ features + ridge, features.T) @ train.flatten(1)
    shape = train.shape[1:]
    error = train - (features @ weights).reshape_as(train)
    q = train.new_tensor([.25, .5, .75])
    lower, median, upper = torch.quantile(error, q, dim=0).unbind(0)
    spread = upper-lower
    ordered = spread.flatten(-3).sort(dim=-1).values
    middle = (ordered.shape[-1] - 1) // 2
    floor = ordered[..., middle, None, None, None] * .1 + .001
    row.update(weights=weights.reshape(-1, *shape), bias=median, spread=spread.maximum(floor))
    centres, _ = condition.predict(row, calibration_poses)
    distance = radius(calibration-centres, row["spread"])
    row["limit"] = torch.quantile(distance.max(1).values, .95, dim=0, interpolation="higher")
    assert row["limit"].shape == shape[:-2] and (row["limit"] > 0).all()
    assert all(torch.isfinite(value).all() for value in row.values())
    return row


def radius(error, spread):
    return (error / spread).square().mean(dim=(-2, -1)).sqrt()


def correction(value, row, pose, spatial):
    centre, distance = condition.predict(row, pose)
    if not bool(distance <= row["support_limit"]):
        return None, 0, False
    error = value-centre
    shrink = (row["limit"] / radius(error, row["spread"]).clamp_min(1e-8)).clamp(max=1)
    active = int((shrink<1).sum())
    if not active:
        return None, 0, True
    change = highpass(untiled((shrink[..., None, None]-1)*error), spatial)
    return change, active, True


def apply(memory, delta, indices, axes):
    if delta is None:
        return memory
    new = packed(memory, indices) + delta @ axes.transpose(-2, -1)
    return with_current(memory, new, indices)


def fixture():
    from v375_current_spatial_envelope.spatial import POSITIONS
    from v380_multiband_state_memory.operators import basis

    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(384)
    x = torch.randn(8, 2, 196, RANK, generator=g)
    assert tiled(x).shape == (8, 2, TILES, 4, RANK)
    torch.testing.assert_close(untiled(tiled(x)), x, rtol=0, atol=0)
    tile = tiled(torch.arange(196).reshape(196, 1))
    assert tile[0, :, 0].tolist() == [0, 1, 14, 15] and tile[7, :, 0].tolist() == [28, 29, 42, 43]
    modes = basis("cpu")
    idx = POSITIONS.reshape(-1)
    axes = torch.eye(2048)[:, :RANK].expand(8, 2, -1, -1)
    mem = [torch.zeros(1, 784, 2048, dtype=torch.bfloat16) for _ in range(8)]
    mem[0][0, idx[0], 0] = 64
    raw = coefficients(mem, modes, idx, axes)
    shape = raw.shape
    poses = torch.rand((9, 2), generator=g)
    cal = torch.rand((3, 4, 2), generator=g)
    pose_row = dict(pose_mean=torch.zeros(4), pose_scale=torch.ones(4),
                    fit_poses=condition.encode(poses), landmarks=condition.encode(poses[:4]),
                    bandwidth=torch.tensor(1.), support_limit=torch.tensor(1e3))
    bank = fit(pose_row, poses, torch.randn(9, *shape, generator=g),
               cal, torch.randn(3, 4, *shape, generator=g))
    delta, active, support = correction(raw, bank, poses[0], modes)
    assert active and support
    torch.testing.assert_close(modes.T @ delta, torch.zeros(8, 2, 25, RANK), rtol=0, atol=2e-5)
    changed = apply(mem, delta, idx, axes)
    assert any(not torch.equal(a, b) for a, b in zip(mem, changed, strict=True))
    assert all(torch.equal(a[:,392:], b[:,392:]) for a,b in zip(mem, changed, strict=True))
    assert all(torch.equal(a[...,RANK:], b[...,RANK:]) for a,b in zip(mem, changed, strict=True))
    bank["support_limit"] = torch.tensor(-1.)
    assert correction(raw, bank, poses[0], modes) == (None, 0, False)
    sketch = torch.randn(2, 2, 72, SKETCH_COLUMNS, generator=g)
    reduced = axes_from_sketch(sketch)
    torch.testing.assert_close(reduced.transpose(-1,-2) @ reduced, torch.eye(RANK).expand(2,2,-1,-1),
                               rtol=0, atol=3e-6)
