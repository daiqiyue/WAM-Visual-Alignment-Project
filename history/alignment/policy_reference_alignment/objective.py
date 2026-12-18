"""Behavior reference loss on exactly the original valid action coordinates."""
import torch


def masked_reference_loss(prediction, reference, action_mask):
    if prediction.ndim != 3 or prediction.shape != reference.shape:
        raise ValueError('Student and reference must share repeated-draw/horizon/action shape')
    mask = torch.as_tensor(action_mask, device=prediction.device)
    if mask.shape != prediction.shape[1:]:
        raise ValueError('Mask must retain the full original padded action shape')
    if not torch.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all():
        raise ValueError('Expected the original binary action validity mask')
    valid = mask.bool().unsqueeze(0).expand_as(prediction)
    if not valid.any():
        raise ValueError('No valid action coordinates')
    # Index BEFORE arithmetic: padding is not a distillation target, including
    # a possible unavailable/NaN value in an independently constructed target.
    student = prediction[valid].float()
    teacher = reference.detach()[valid].float()
    if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
        raise ValueError('Nonfinite valid-coordinate prediction or reference')
    return (student - teacher).square().mean()
