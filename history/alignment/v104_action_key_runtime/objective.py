"""Align spatial relations in all eight native frozen action-key spaces.

Teacher representations appear only in this loss. The temporal grouping and
nominal crop mapping are inherited unchanged from the verified H17 objective.
"""
import torch
from v97_temporal_correspondence.objective import native_fields, relations, bidirectional_KL


def key_relation_loss(keys, current, near, valid, target):
    assert target in ('current', 'future') and set(keys) == set(range(8))
    batch = next(iter(keys.values())).shape[0]
    assert current.shape == near.shape and current.shape[:3] == (batch, 2, 64)
    keep = valid.reshape(-1).bool()
    assert keep.shape == (batch,)
    if not bool(keep.any()):
        # Do not perform arithmetic on missing/NaN teacher targets.
        return sum(value.float().sum() * 0 for value in keys.values())
    teacher_current = current[keep].detach()
    teacher_next = (current if target == 'current' else near)[keep].detach()
    truth = relations(teacher_current, teacher_next).detach()
    assert bool(torch.isfinite(truth).all()), 'A valid teacher target is not finite'
    losses = []
    for index in range(8):
        field = native_fields(keys[index])
        assert field.shape[0] == batch
        prediction = relations(field[keep, 0], field[keep, 1])
        losses.append(bidirectional_KL(prediction, truth))
    return torch.stack(losses).mean()


@torch.no_grad()
def key_metrics(keys, current, near, valid):
    """Report every reader/view; never select a favorable subset of readers."""
    assert set(keys) == set(range(8))
    keep = valid.reshape(-1).bool()
    if not bool(keep.any()):
        return None
    truth = relations(current[keep], near[keep])
    present = relations(current[keep], current[keep])
    rows = []
    for index in range(8):
        field = native_fields(keys[index])[keep]
        student = relations(field[:, 0], field[:, 1])
        repeated = relations(field[:, 0], field[:, 0])
        for view, name in enumerate(('external', 'wrist')):
            rows.append(dict(reader=index, view=name,
                future_KL=float(bidirectional_KL(student[:, view], truth[:, view])),
                current_KL=float(bidirectional_KL(student[:, view], present[:, view])),
                repeat_student_future_KL=float(bidirectional_KL(repeated[:, view], truth[:, view])),
                repeat_teacher_future_KL=float(bidirectional_KL(present[:, view], truth[:, view]))))
    return rows
