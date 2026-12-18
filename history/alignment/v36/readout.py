"""A zero-initialized, current-only residual in the existing action memories."""
import torch
from torch import nn


def arrange_current(values):
    assert values.ndim == 4 and tuple(values.shape[:3]) == (2, 14, 14)
    # Cosmos token order is [time, row, external-column + wrist-column].
    return torch.cat([values[0], values[1]], dim=1).reshape(1, 392, values.shape[-1])


class CurrentSemanticReadout(nn.Module):
    def __init__(self, teacher_dim=768, video_dim=2048, width=128):
        super().__init__()
        self.teacher_dim, self.video_dim = teacher_dim, video_dim
        self.layers = nn.Sequential(nn.LayerNorm(teacher_dim), nn.Linear(teacher_dim, width),
                                    nn.SiLU(), nn.Linear(width, video_dim))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, memories, current):
        assert len(memories) == 8 and current.shape == (1, 392, self.teacher_dim)
        assert not current.requires_grad, 'Both sources are detached from the action branch'
        delta = self.layers(current.float())
        result = []
        for memory in memories:
            assert memory.shape == (1, 784, self.video_dim)
            result.append(torch.cat([memory[:, :392] + delta.to(memory.dtype), memory[:, 392:]], dim=1))
        return result
