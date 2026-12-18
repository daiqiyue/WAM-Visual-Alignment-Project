"""Prioritize wrist relations around patches that change in clean demonstrations."""
import torch
from torch.nn import functional as F

from v114_dino_spatial_relation.objective import camera_time_groups


def unmatched_change(source, target, grid):
    batch, tokens, channels = target.shape
    assert tokens == grid * grid and source.shape == target.shape
    target_image = target.transpose(1, 2).reshape(batch, channels, grid, grid)
    nearby = F.unfold(target_image, kernel_size=3, padding=1).reshape(batch, channels, 9, tokens)
    local_similarity = (nearby * source.transpose(1, 2).unsqueeze(2)).sum(dim=1)
    in_image = F.unfold(target.new_ones((1, 1, grid, grid)), kernel_size=3, padding=1).bool()
    return (1 - local_similarity.masked_fill(~in_image, -torch.inf).amax(dim=1)).clamp_(0, 2)


@torch.no_grad()
def patch_weights(teacher, future_valid, grid):
    """Teacher-only weights. Group 0 keeps uniform weights when future is invalid."""
    weights = teacher.new_ones(teacher.shape[:-1])
    if not bool(future_valid.any()):
        return weights
    current = teacher[future_valid, 0]
    future = teacher[future_valid, 1]
    changes = torch.stack((unmatched_change(current, future, grid), unmatched_change(future, current, grid)), dim=1)
    cutoff = changes.sort(dim=-1, stable=True).values[..., -(grid*grid//4)]
    weights[future_valid] += 3 * (changes >= cutoff.unsqueeze(-1)).float()
    return weights


def wrist_change_affinity(action_features, teacher_targets, valid_tokens, *, grid=14):
    assert action_features.shape[:2] == teacher_targets.shape[:2] == valid_tokens.shape
    assert valid_tokens.dtype == torch.bool and grid >= 2
    token_mask = camera_time_groups(valid_tokens.unsqueeze(-1), grid)[..., 0]
    group_mask = token_mask[..., 0]
    assert bool((token_mask == group_mask.unsqueeze(-1)).all()) and bool(group_mask[:, 0].all())
    wrist_mask = group_mask[:, :, 1]
    with torch.autocast(device_type=action_features.device.type, enabled=False):
        raw_student = camera_time_groups(action_features, grid)[:, :, 1].float()
        raw_teacher = camera_time_groups(teacher_targets.detach(), grid)[:, :, 1].float()
        student = F.normalize(raw_student[wrist_mask], dim=-1)
        # An unavailable future may contain NaNs. Exclude it before normalization.
        teacher = F.normalize(raw_teacher.masked_fill(~wrist_mask[..., None, None], 0), dim=-1)
        weight = patch_weights(teacher, wrist_mask[:, 1], grid)[wrist_mask]
        reference = teacher[wrist_mask]
        deviation = (student @ student.transpose(-2, -1) - reference @ reference.transpose(-2, -1)).square()
        pairs = ~torch.eye(grid*grid, dtype=torch.bool, device=student.device)
        pair_weight = ((weight[..., :, None] + weight[..., None, :]) * 0.5)[:, pairs]
        return ((deviation[:, pairs] * pair_weight).sum(dim=-1) / pair_weight.sum(dim=-1)).mean()
