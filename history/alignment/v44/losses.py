"""Aligned current/future patch coordinates; target statistics are loss-only."""
import torch


def time_view(value):
    assert value.ndim == 3 and value.shape[1] == 784
    return value.reshape(value.shape[0], 2, 14, 2, 14, value.shape[-1]).permute(0, 1, 3, 2, 4, 5).reshape(value.shape[0], 2, 2, 196, value.shape[-1])


def temporal_delta(prediction, target, future_valid, floors):
    p, t = time_view(prediction.float()), time_view(target.detach().float())
    dp, dt = p[:, 1] - p[:, 0], t[:, 1] - t[:, 0]
    floor = dt.new_tensor(floors).reshape(1, 2)
    assert bool((floor > 0).all()) and not t.requires_grad
    rms = dt.square().mean(dim=(-1, -2)).sqrt()
    denominator = torch.maximum(rms, floor).detach()
    errors = ((dp - dt) / denominator[..., None, None]).square().mean(dim=(-1, -2))
    null = (dt / denominator[..., None, None]).square().mean(dim=(-1, -2))
    valid = float(future_valid[0])
    loss = errors.mean() * valid
    details = dict(per_camera_MSE=(errors[0] * valid).detach().cpu().tolist(),
        zero_change_MSE=float(null.mean() * valid), valid_future=bool(valid),
        target_RMS_per_camera=rms[0].detach().cpu().tolist(),
        denominator_per_camera=denominator[0].detach().cpu().tolist())
    return loss, details
