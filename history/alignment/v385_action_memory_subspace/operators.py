"""Fit a joint current-memory correction with no frozen policy parameter updates."""

import torch

from v376_spatial_band_causality.probe import packed, with_current
from v378_state_conditioned_memory import condition


RANK = 16
SKETCH_SIZE = 24
CURRENT_SHAPE = (8, 2, 196, 2048)
POSE_KEYS = ("pose_mean", "pose_scale", "fit_poses", "landmarks", "bandwidth", "support_limit")


def compact_axes(sketch, rank=RANK):
    """Take orthonormal leading rows of a short, wide random sketch."""
    gram = sketch @ sketch.T
    eigen, vectors = torch.linalg.eigh((gram + gram.T) * .5)
    selected = eigen[-rank:]
    assert (selected > 1e-8 * eigen[-1]).all() and torch.isfinite(selected).all()
    return (vectors[:, -rank:].T @ sketch) * selected.rsqrt()[:, None]


def reload_axes(q):
    """Orthogonalize the exact stored half-precision rows in their existing order."""
    value = q.float()
    gram = value @ value.T
    chol = torch.linalg.cholesky((gram + gram.T) * .5)
    return torch.linalg.solve_triangular(chol, value, upper=False)


def sketched_add(target, weight, sample):
    target.addmm_(weight[:, None], sample[None, :])


def action_loss_gradient(rt, item, memory, seed, verify=False):
    """Differentiate the released four-step action sampler only with respect to its input."""
    head = rt.model.action_model
    action = head.native
    device = memory[0].device
    state = torch.as_tensor(item["state"], device=device, dtype=action.dtype)[None]
    target = torch.as_tensor(item["actions"][:4, :3], device=device, dtype=torch.float32)
    mask = torch.as_tensor(item["action_mask"][:4, :3], device=device, dtype=torch.bool)
    assert mask.any() and action.num_inference_timesteps == 4
    leaves = [x.detach().requires_grad_(True) for x in memory]
    with (torch.enable_grad(), torch.random.fork_rng(devices=[device]),
          torch.autocast("cuda", dtype=torch.bfloat16), head.routed(leaves)):
        torch.manual_seed(seed+1)
        torch.cuda.manual_seed_all(seed+1)
        prediction = action.predict_action.__wrapped__(action, leaves[0], state)
        loss = ((prediction[0, :4, :3].float() - target)[mask]).square().mean()
        gradients = torch.autograd.grad(loss, leaves)
    assert head.routing_trace == list(range(8))*4 and head._memories is None
    error = 0.
    if verify:
        with (torch.no_grad(), torch.random.fork_rng(devices=[device]),
              torch.autocast("cuda", dtype=torch.bfloat16)):
            torch.manual_seed(seed+1)
            torch.cuda.manual_seed_all(seed+1)
            native = head.predict_action(memory, state)
        error = float((native.float() - prediction.detach().float()).abs().max())
        assert error == 0. and head.routing_trace == list(range(8))*4
    return gradients, float(loss.detach()), error


def projected(x, axes):
    return axes @ x.reshape(-1)


def fit(pose_row, train_pose, coeff, calibration_pose, calibration_coeff):
    row = {key: pose_row[key] for key in POSE_KEYS}
    normalized = (condition.encode(train_pose) - row["pose_mean"]) / row["pose_scale"]
    torch.testing.assert_close(normalized, row["fit_poses"], rtol=0, atol=1e-6)
    x = condition.design(normalized, row["landmarks"], row["bandwidth"])
    reg = torch.eye(x.shape[-1], device=x.device) * condition.RIDGE
    reg[0, 0] = 0
    weights = torch.linalg.solve(x.T @ x + reg, x.T @ coeff)
    residual = coeff - x @ weights
    lower, centre, upper = torch.quantile(residual, coeff.new_tensor([.25,.5,.75]), dim=0).unbind(0)
    spread = upper-lower
    scale = spread.clamp_min(.1 * spread.sort().values[(spread.numel()-1)//2] + .001)
    row.update(weights=weights, bias=centre, spread=scale)
    calibrated, _ = condition.predict(row, calibration_pose)
    distances = radius(calibration_coeff-calibrated, scale)
    row["limit"] = torch.quantile(distances.max(1).values, .95, interpolation="higher")
    assert row["limit"] > 0 and all(torch.isfinite(value).all() for value in row.values())
    return row


def radius(delta, spread):
    return (delta / spread).square().mean(-1).sqrt()


def correction(coeff, row, pose):
    center, nearest = condition.predict(row, pose)
    if not bool(nearest <= row["support_limit"]):
        return None, False
    residual = coeff-center
    distance = radius(residual, row["spread"])
    if not bool(distance > row["limit"]):
        return None, True
    return (row["limit"]/distance - 1.) * residual, True


def apply(memory, current, delta, axes, indices):
    if delta is None:
        return memory
    aligned = current + (delta @ axes).reshape(current.shape)
    return with_current(memory, aligned, indices)


def fixture():
    from v375_current_spatial_envelope.spatial import POSITIONS

    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(385)
    sketch = torch.zeros(24, 128)
    for _ in range(39):
        sketched_add(sketch, torch.randn(24, generator=rng), torch.randn(128, generator=rng))
    axes = reload_axes(compact_axes(sketch).half())
    torch.testing.assert_close(axes @ axes.T, torch.eye(RANK), rtol=0, atol=2e-6)
    residual = torch.randn(128, generator=rng)
    reconstructed = projected(residual, axes) @ axes
    torch.testing.assert_close(projected(residual-reconstructed, axes), torch.zeros(RANK), rtol=0, atol=2e-6)
    poses = torch.rand(17, 2, generator=rng)
    cal = torch.rand(5, 4, 2, generator=rng)
    task = dict(pose_mean=torch.zeros(4), pose_scale=torch.ones(4),fit_poses=condition.encode(poses),
                landmarks=condition.encode(poses[:8]),bandwidth=torch.tensor(1.),support_limit=torch.tensor(1e3))
    row = fit(task, poses, torch.randn(17,RANK,generator=rng), cal, torch.randn(5,4,RANK,generator=rng))
    field, _ = condition.predict(row, poses[0]); large = field+10*row["spread"]
    delta, support = correction(large,row,poses[0]); assert support and delta is not None
    torch.testing.assert_close(radius(large+delta-field,row["spread"]), row["limit"], rtol=0, atol=2e-6)
    task["support_limit"] = torch.tensor(-1.)
    row["support_limit"] = task["support_limit"]
    assert correction(large,row,poses[0]) == (None, False)
    idx = POSITIONS.reshape(-1)
    mem = [torch.ones(1,784,2048,dtype=torch.bfloat16) for _ in range(8)]
    x = packed(mem,idx)
    q = torch.zeros((2,x.numel()))
    q[0,0] = 1.; q[1,-1] = 1.
    after = apply(mem,x,torch.tensor([2.,-1.]),q,idx)
    assert torch.equal(packed(after,idx).flatten()[[0,-1]], torch.tensor([3.,0.]))
    assert all(torch.equal(a[:,392:],b[:,392:]) for a,b in zip(mem,after,strict=True))
