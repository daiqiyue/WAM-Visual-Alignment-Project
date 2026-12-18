"""Apply the tested DINO affinity target to wrist tokens at both latent times."""
import torch
from torch.nn import functional as F

from v114_dino_spatial_relation.objective import camera_time_groups


def wrist_affinity_loss(action_features, teacher_targets, valid_tokens, *, grid=14):
    assert action_features.shape[:2] == teacher_targets.shape[:2] == valid_tokens.shape
    assert valid_tokens.dtype == torch.bool
    mask = camera_time_groups(valid_tokens.unsqueeze(-1), grid)[..., 0]
    groups = mask[..., 0]
    assert bool((groups.unsqueeze(-1) == mask).all()), 'Partial validity within a camera/time group'
    assert bool(groups[:, 0].all()), 'The current observation must be valid'
    wrist_groups = groups[:, :, 1]
    student = F.normalize(camera_time_groups(action_features, grid)[:, :, 1][wrist_groups].float(), dim=-1)
    teacher = F.normalize(camera_time_groups(teacher_targets.detach(), grid)[:, :, 1][wrist_groups].float(), dim=-1)
    with torch.autocast(device_type=student.device.type, enabled=False):
        student_affinity = student @ student.transpose(-2, -1)
        teacher_affinity = teacher @ teacher.transpose(-2, -1)
        valid_pairs = ~torch.eye(grid * grid, dtype=torch.bool, device=student.device)
        return (student_affinity - teacher_affinity)[:, valid_pairs].square().mean()
