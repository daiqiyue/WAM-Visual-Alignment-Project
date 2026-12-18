"""Project one auxiliary gradient against a fixed action gradient."""
import torch


def inner(first, second):
    return sum((a.double() * b.double()).sum() for a, b in zip(first, second)
               if a is not None and b is not None)


def project_auxiliary(action, auxiliary):
    """Treat missing entries as zeros in the concatenated shared-parameter vector."""
    assert len(action) == len(auxiliary)
    norm_squared = inner(action, action)
    dot = inner(action, auxiliary)
    coefficient = float(dot / norm_squared) if float(norm_squared) > 0 else 0.0
    if coefficient >= 0:
        return list(auxiliary), coefficient
    projected = []
    for reference, value in zip(action, auxiliary):
        if reference is None:
            projected.append(value)
        else:
            base = torch.zeros_like(reference) if value is None else value
            projected.append(base - coefficient * reference)
    return projected, coefficient
