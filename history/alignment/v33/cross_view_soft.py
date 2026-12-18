"""Confidence-weighted soft semantic correspondence across current cameras."""
import math
import torch
from torch.nn import functional as F
from .losses import current_views


def cross_view(memories, teacher):
    target = F.normalize(current_views(teacher.detach()).float(), dim=-1)
    teacher_logits = target[:, 0] @ target[:, 1].transpose(-1, -2) / 0.1
    directions = []
    for logits in (teacher_logits, teacher_logits.transpose(-1, -2)):
        log_probability = F.log_softmax(logits, dim=-1)
        probability = log_probability.exp()
        entropy = -(probability * log_probability).sum(dim=-1)
        confidence = (1 - entropy / math.log(logits.shape[-1])).clamp_min(0)
        directions.append((probability, log_probability, confidence))
    losses = []
    for memory in memories:
        student = F.normalize(current_views(memory).float(), dim=-1)
        logits = student[:, 0] @ student[:, 1].transpose(-1, -2) / 0.1
        for student_logits, (probability, log_probability, confidence) in zip(
            (logits, logits.transpose(-1, -2)), directions
        ):
            divergence = (probability * (log_probability - F.log_softmax(student_logits, dim=-1))).sum(dim=-1)
            losses.append((divergence * confidence).sum() / confidence.sum().clamp_min(1e-8))
    confidence = torch.cat([direction[2].flatten() for direction in directions])
    return torch.stack(losses).mean(), dict(
        matches=int((confidence > 1e-8).sum()),
        matches_definition='nonuniform soft correspondence rows across both camera directions',
        mean_teacher_confidence=float(confidence.mean()),
        temperature=0.1, supervised_memories=len(memories),
        target='teacher cross-camera cosine softmax', revision=1,
    )
