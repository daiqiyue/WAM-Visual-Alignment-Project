"""Bound edits to excess residuals outside local clean Cosmos support."""

import torch


ALPHA = .25


def residual(value, examples):
    """Return the residual to the local affine span with a small ridge floor."""
    local = examples.transpose(0, 1).float()
    center = local.mean(dim=1)
    basis = local - center[:, None, :]
    centered = value.float() - center
    width = basis.shape[-1]
    kernel = basis @ basis.transpose(1, 2) / width
    scale = kernel.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    ridge = torch.eye(local.shape[1], dtype=kernel.dtype, device=kernel.device)
    kernel = kernel + ridge * (1e-6 + .01*scale[:, None, None])
    rhs = (basis @ centered[..., None]) / width
    coordinates = torch.linalg.solve(kernel, rhs)
    return centered - (basis.transpose(1, 2) @ coordinates).squeeze(-1), centered


def candidate(value, examples):
    assert value.ndim == 2 and examples.shape[1:] == value.shape and len(examples) == 6
    diff, centered = residual(value, examples)
    magnitudes = []
    for i in range(len(examples)):
        fitted, _ = residual(examples[i], torch.cat((examples[:i], examples[i+1:])))
        magnitudes.append(fitted.square().mean(dim=-1).sqrt())
    radius = torch.stack(magnitudes).amax(dim=0)
    magnitude = diff.square().mean(dim=-1).sqrt()
    extra = (magnitude - radius).clamp_min(0.)
    correction = diff * (ALPHA * extra / magnitude.clamp_min(1e-12))[:, None]
    central_rms = centered.square().mean(dim=-1).sqrt()
    control = centered * (ALPHA * extra / central_rms.clamp_min(1e-12))[:, None]
    assert torch.isfinite(correction).all() and torch.isfinite(control).all()
    return correction, control, extra > 0.


def edit(native, refs, positions):
    assert native.ndim == 3 and native.shape[0] == 1 and native.shape[1] == 784
    q = native[0, positions]
    tangent, isotropic, mask = candidate(q, refs)
    edited, control = native.clone(), native.clone()
    edited[0, positions] = torch.where(mask[:, None], (q.float()-tangent).to(q.dtype), q)
    control[0, positions] = torch.where(mask[:, None], (q.float()-isotropic).to(q.dtype), q)
    assert torch.equal(native[:, 392:], edited[:, 392:]) and torch.equal(native[:, 392:], control[:, 392:])
    return edited, control, mask


def fixture():
    refs = torch.zeros(6, 392, 4)
    refs[:, :, 0] = torch.linspace(-3., 3., 6)[:, None]
    x = torch.zeros(1, 784, 4, dtype=torch.bfloat16)
    x[:, :392, 0] = 1.
    x[0, 20, 1] = 4.
    x[:, 392:, :] = 9.
    index = torch.arange(392)
    updated, control, active = edit(x, refs, index)
    assert not active[:20].any() and not active[21:].any() and active[20]
    assert updated[0, 20, 0] == x[0, 20, 0] and updated[0, 20, 1] < x[0, 20, 1]
    assert control[0, 20, 0] < x[0, 20, 0]
    diff, radial, _ = candidate(x[0, :392], refs)
    torch.testing.assert_close(diff.norm(dim=-1), radial.norm(dim=-1), atol=1e-6, rtol=1e-6)
    constant = torch.full((6, 3, 4), 4.)
    d1, d2, activity = candidate(constant[0], constant)
    assert not activity.any() and not d1.any() and not d2.any()
