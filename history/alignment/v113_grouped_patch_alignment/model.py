"""AGRA-style supervision on a representation read by the fresh action head."""
import torch
from torch import nn
from torch.nn import functional as F

from v111_scratch_multilayer_head.head import ScratchMultiLayerHead

ALIGNED_LAYER = 17
GRID = 14
CAMERAS = 2
GROUPS = ((0,), (2, 4, 6, 8))
TOKEN_COUNT = 2 * CAMERAS * GRID * GRID


@torch.no_grad()
def group_patch_targets(per_frame, future_valid):
    """Convert B,frame,view,row,col,C into native B,T,row,view,col,C."""
    assert per_frame.ndim == 6 and per_frame.shape[1:5] == (5, CAMERAS, GRID, GRID)
    assert future_valid.dtype == torch.bool and future_valid.shape == (per_frame.shape[0], 4)
    full_future = future_valid.all(dim=1)
    normalized = F.normalize(per_frame.float(), dim=-1)
    first = normalized[:, 0]
    future = normalized[:, 1:].mean(dim=1)
    grouped = torch.stack((first, future), dim=1)
    grouped = grouped.permute(0, 1, 3, 2, 4, 5).reshape(per_frame.shape[0], TOKEN_COUNT, -1)
    group_mask = torch.stack((torch.ones_like(full_future), full_future), dim=1)
    return grouped, group_mask.repeat_interleave(TOKEN_COUNT // 2, dim=1)


class GroupedPatchActionHead(nn.Module):
    """Shared policy adapter. Teacher tensors enter patch_loss exclusively."""

    def __init__(self, width=160, *, video_dim=2048, rank=16, teacher_dim=768, seed=111000):
        super().__init__()
        self.action_head = ScratchMultiLayerHead(width, seed=seed, video_dim=video_dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 113)
            self.video_adapter_down = nn.Linear(video_dim, rank, bias=False)
            self.video_adapter_up = nn.Linear(rank, video_dim, bias=False)
            nn.init.zeros_(self.video_adapter_up.weight)
            self.patch_projector = nn.Sequential(
                nn.LayerNorm(video_dim),
                nn.Linear(video_dim, 256),
                nn.GELU(),
                nn.Linear(256, teacher_dim),
            )

    def action_features(self, features):
        raw = features[ALIGNED_LAYER]
        assert raw.shape[-2] == TOKEN_COUNT
        value = raw.float()
        update = self.video_adapter_up(F.gelu(self.video_adapter_down(F.layer_norm(value, (value.shape[-1],)))))
        scale = value.detach().square().mean(dim=-1, keepdim=True).sqrt()
        return {**features, ALIGNED_LAYER: value + scale * update.float()}

    def patch_loss(self, adapted_features, targets, token_mask):
        source = adapted_features[ALIGNED_LAYER]
        predicts = self.patch_projector(source)
        assert predicts.shape == targets.shape and token_mask.shape == predicts.shape[:2]
        assert token_mask.dtype == torch.bool
        # Index rather than multiply by zero, so invalid targets never enter
        # the cosine calculation and cannot change the gradient.
        distances = 1 - F.cosine_similarity(predicts[token_mask].float(), targets.detach()[token_mask].float(), dim=-1)
        return distances.mean()

    def forward(self, features, actions, mask, state, *, repeats=4):
        return self.action_head(self.action_features(features), actions, mask, state, repeats=repeats)

    def training_losses(self, features, actions, mask, state, *, repeats=4, targets=None, token_mask=None):
        adapted = self.action_features(features)
        action_loss = self.action_head(adapted, actions, mask, state, repeats=repeats)
        if targets is None:
            assert token_mask is None
            return action_loss, None
        return action_loss, self.patch_loss(adapted, targets, token_mask)

    @torch.no_grad()
    def predict_action(self, features, state):
        return self.action_head.predict_action(self.action_features(features), state)
