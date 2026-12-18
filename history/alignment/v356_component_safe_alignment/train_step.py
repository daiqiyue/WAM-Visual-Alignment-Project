"""Component-constrained auxiliary update for the original 784-token policy."""

import torch

from v331_current_spatial_edges import train
from v335_spatial_video_gradient_cap import experiment as capped
from v355_action_component_gradient.probe import COMPONENTS, separate

from .constraints import closest_halfspace_update


LABELS = ("aggregate", *COMPONENTS[:3])


@torch.no_grad()
def constrain(params, gradients, aux, variance, eps):
    def pack(items):
        return torch.cat([(torch.zeros_like(p) if x is None else x).detach().reshape(-1)
                          for p, x in zip(params, items, strict=True)]).double()

    denominator = pack(variance).sqrt() + eps
    normals = torch.stack([pack(g) / denominator for g in gradients])
    magnitudes = torch.linalg.vector_norm(normals, dim=1)
    valid = magnitudes > 0
    normals = normals[valid] / magnitudes[valid, None]
    change = pack(aux)
    magnitude = torch.linalg.vector_norm(change)
    if not len(normals) or not bool(magnitude):
        return aux, dict(before={}, after={}, correction_norm=0.)
    initial = (normals @ change) / magnitude
    multipliers = closest_halfspace_update((normals @ normals.T).cpu().numpy(), initial.cpu().numpy())
    coeffs = torch.from_numpy(multipliers).to(device=change.device)
    offset = magnitude * (coeffs @ normals)
    projected = (change + offset).to(params[0].dtype)
    final = (normals @ projected.double()) / magnitude
    assert torch.isfinite(final).all() and float(final.min()) >= -2e-7
    assert float(projected.double().norm()) <= float(magnitude) * (1 + 2e-7)
    labels = [label for label, flag in zip(LABELS, valid.cpu().tolist(), strict=True) if flag]
    stats = dict(before=dict(zip(labels, initial.cpu().tolist(), strict=True)),
                 after=dict(zip(labels, final.cpu().tolist(), strict=True)), correction_norm=float(offset.norm()))
    sections = projected.split([p.numel() for p in params])
    values = tuple(None if a is None and not bool(v.count_nonzero()) else v.view_as(p)
                   for p, a, v in zip(params, aux, sections, strict=True))
    return values, stats


def step(runtime, opt, data, spec, targets, weight, enabled, inspect=False):
    index = spec["index"]
    item = data.at(spec["window"])
    assert item["split"] == "train" and item["key"] == spec["key"]
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)

    captured = []
    decoder = runtime.model.action_model.native.action_decoder
    handle = decoder.register_forward_hook(lambda _m, _args, out: captured.append(out)) if enabled else None
    try:
        action, memories = train.actor_memory(runtime, item, index)
    finally:
        if handle is not None:
            handle.remove()
    spatial = geometry = gradient = None
    if enabled:
        assert len(captured) == 1 and item["actions"].shape == (8, 8)
        vector = captured[0]
        video_params = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
        bridge_params = [p for p in runtime.model.action_model.bridge.parameters() if p.requires_grad]
        assert video_params and bridge_params
        signal, = torch.autograd.grad(action, vector, retain_graph=True)
        pieces = separate(signal, 8)
        assert not bool(pieces[-1].count_nonzero())
        gradients = [torch.autograd.grad(vector, video_params, part, allow_unused=True, retain_graph=True)
                     for part in pieces[:3]]
    action.backward(retain_graph=enabled)
    if enabled:
        dirs = [tuple(p.grad for p in video_params), *gradients]
        eps, = {group["eps"] for group in opt.param_groups}
        variance = [opt.state[p]["exp_avg_sq"] for p in video_params]
        spatial, _ = train.objective.spatial_loss(memories, targets(item["current"]))
        probes = list(memories) if inspect else []
        all_aux = torch.autograd.grad(weight * spatial, [*probes, *video_params, *bridge_params], allow_unused=True)
        first = len(probes)
        aux = all_aux[first:first + len(video_params)]
        bridge_aux = all_aux[first + len(video_params):]
        projected, geometry = constrain(video_params, dirs, aux, variance, eps)
    video = None
    if item["future_valid"].all():
        ordinary_video = runtime.video_training_pass(item["current"], item["future_rgb"], 110000 + index)
        ordinary_video.backward()
        video = float(ordinary_video.detach())
    if enabled:
        ordinary = train.norms([p.grad for p in video_params])
        projected_norm = train.norms(projected)
        scale = capped.group_cap(ordinary, projected_norm)
        with torch.no_grad():
            for params, grads, factor in ((video_params, projected, scale), (bridge_params, bridge_aux, 1.)):
                for p, g in zip(params, grads, strict=True):
                    if g is not None:
                        if p.grad is None:
                            p.grad = g.detach() * factor
                        else:
                            p.grad.add_(g, alpha=factor)
        applied = projected_norm * scale
        geometry.update(raw_norm=train.norms(aux), projected_norm=projected_norm,
                        ordinary_norm=ordinary, applied_norm=applied, cap=scale)
        if inspect:
            gradient = dict(video_lora=applied, current_cells=train.objective.gradient_support(all_aux[:first]),
                            future_direct_zero=True)
    clip = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad], 1.)
    assert torch.isfinite(clip) and torch.isfinite(action)
    opt.step()
    return dict(step=index + 1, key=item["key"], action=float(action.detach()), video=video, gradient=gradient,
                spatial=None if spatial is None else float(spatial.detach()), component_projection=geometry)
