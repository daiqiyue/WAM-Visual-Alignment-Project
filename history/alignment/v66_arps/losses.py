"""Detached teacher targets and a proposed action-innovation-weighted alignment."""
import torch
from torch import nn
from torch.nn import functional as F


def representation_loss(prediction, target, valid_horizons):
    assert prediction.shape == target.shape and prediction.ndim == 5
    target = target.detach().float()
    prediction = prediction.float()
    assert valid_horizons.shape == prediction.shape[:2]
    mask = valid_horizons.bool()[:, :, None, None].expand(prediction.shape[:-1])
    assert bool(torch.isfinite(prediction).all())
    # Invalid episode-end groups may be NaN sentinels. Index before any arithmetic.
    prediction, target = prediction[mask], target[mask]
    if not target.numel():
        return prediction.sum() * 0
    assert bool(torch.isfinite(target).all())
    nonzero = target.norm(dim=-1) > 1e-6
    cosine = (1 - F.cosine_similarity(prediction[nonzero], target[nonzero], dim=-1)).mean() if bool(nonzero.any()) else prediction.sum() * 0
    return cosine + F.smooth_l1_loss(prediction, target, beta=1.)


def state_loss(predictions, current_teacher, future_teacher, valid_horizons):
    assert current_teacher.ndim == 4 and future_teacher.ndim == 5
    delta = future_teacher.detach() - current_teacher.detach()[:, None]
    absolute = representation_loss(predictions['absolute'], future_teacher, valid_horizons)
    change = representation_loss(predictions['delta'], delta, valid_horizons)
    return dict(absolute=absolute, delta=change, total=absolute + change)


class FrozenInnovationMetric(nn.Module):
    """Optional extension: directions chosen by train-only residual action readability.

    weights maps flattened horizon/view pooled teacher changes to action residuals.
    It is a training loss metric, never an input to the deployed policy.
    """
    def __init__(self, weights):
        super().__init__()
        assert weights.ndim == 2 and bool(torch.isfinite(weights).all())
        self.register_buffer('weights', weights.detach().float().clone())

    def forward(self, predicted_delta, teacher_delta, valid_horizons):
        # This cross-horizon readout is used only for complete horizon groups.
        valid = valid_horizons.bool().all(dim=1)
        p = predicted_delta[valid].float().mean(dim=-2).flatten(1)
        t = teacher_delta[valid].detach().float().mean(dim=-2).flatten(1)
        assert p.shape[-1] == self.weights.shape[0]
        if not p.shape[0]:
            return p.sum() * 0
        scale = self.weights.square().sum().sqrt().clamp_min(1e-6)
        return F.smooth_l1_loss(p @ (self.weights / scale), t @ (self.weights / scale))
