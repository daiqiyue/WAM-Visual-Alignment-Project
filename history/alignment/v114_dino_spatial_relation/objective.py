"""Within-view, within-time patch affinities on the action-facing H17 memory."""
import torch
from torch.nn import functional as F


def camera_time_groups(value, grid=14):
    """Decode native B,T,row,view,col,C order into B,T,view,patch,C."""
    assert value.ndim == 3 and value.shape[1] == 4 * grid * grid and grid > 1
    batch, _, channels = value.shape
    return value.reshape(batch, 2, grid, 2, grid, channels).permute(0, 1, 3, 2, 4, 5).flatten(3, 4)


def spatial_affinity_loss(action_features, teacher_targets, valid_tokens, *, grid=14):
    """Compare cosine affinities of registered patch pairs, skipping masked groups."""
    assert action_features.shape[:2] == teacher_targets.shape[:2] == valid_tokens.shape
    assert valid_tokens.dtype == torch.bool
    mask = camera_time_groups(valid_tokens.unsqueeze(-1), grid)[..., 0]
    groups = mask[..., 0]
    assert bool((groups.unsqueeze(-1) == mask).all()), 'Partial validity within a camera/time group'
    assert bool(groups[:, 0].all()), 'The current observation must be valid'

    # Exclude an unavailable group before normalization; values in it need not be finite.
    student = F.normalize(camera_time_groups(action_features, grid)[groups].float(), dim=-1)
    teacher = F.normalize(camera_time_groups(teacher_targets.detach(), grid)[groups].float(), dim=-1)
    # Keep the comparison in FP32 even when invoked from the BF16 action forward.
    with torch.autocast(device_type=student.device.type, enabled=False):
        student_affinity = student @ student.transpose(-2, -1)
        teacher_affinity = teacher @ teacher.transpose(-2, -1)
        off_diagonal = ~torch.eye(grid * grid, dtype=torch.bool, device=student.device)
        return (student_affinity - teacher_affinity)[:, off_diagonal].square().mean()
