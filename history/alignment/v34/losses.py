"""Detached action-loss sensitivity changes only patch-supervision weights."""
import torch
from torch.nn import functional as F


def view_groups(tokens):
    """[B,784] to [B,time,view,196], preserving the audited Cosmos order."""
    assert tokens.ndim == 2 and tokens.shape[1] == 784
    return tokens.reshape(-1, 2, 14, 2, 14).permute(0, 1, 3, 2, 4).reshape(-1, 2, 2, 196)


def flatten_groups(groups):
    assert groups.shape[1:] == (2, 2, 196)
    return groups.reshape(-1, 2, 2, 14, 14).permute(0, 1, 3, 2, 4).reshape(-1, 784)


def sensitivity_weights(action_loss, memories):
    gradients = torch.autograd.grad(action_loss, memories, retain_graph=True)
    scores = torch.stack([g.detach().float().norm(dim=-1) for g in gradients]).mean(dim=0)
    groups = view_groups(scores)
    assert torch.isfinite(groups).all()
    mean = groups.mean(dim=-1, keepdim=True)
    relative = groups / mean.clamp_min(1e-30)
    relative = torch.where(mean > 1e-30, relative, torch.ones_like(relative))
    # Each time/view keeps equal total supervision. Half remains uniform.
    weights = flatten_groups(0.5 + 0.5 * relative).detach()
    assert not weights.requires_grad
    return weights, groups


def patch_loss(runtime, features, target, future_valid, weights):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        predicted = runtime.model.alignment_projector(features[17])
    errors = 1 - F.cosine_similarity(predicted.float(), target.float(), dim=-1)
    mask = predicted.new_tensor([1., float(future_valid[0])]).repeat_interleave(392)[None]
    assert weights.shape == errors.shape and not weights.requires_grad
    return (errors * mask * weights).sum() / mask.sum()
