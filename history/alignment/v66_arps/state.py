"""Cosmos predictive bottleneck. This is a new adaptation, not released ARPS code."""
import torch
from torch import nn


def current_camera_tokens(value, grid=14):
    """Native flattening: time,row,camera,column; never reshape cameras as time."""
    assert value.ndim == 3 and value.shape[1] == 4 * grid * grid
    batch, _, channels = value.shape
    return value.reshape(batch, 2, grid, 2, grid, channels)[:, 0].permute(
        0, 2, 1, 3, 4).reshape(batch, 2, grid * grid, channels)


class StateBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm_self = nn.LayerNorm(width)
        self.norm_cross = nn.LayerNorm(width)
        self.norm_mlp = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=0, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=0, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, states, memory):
        query = self.norm_self(states)
        states = states + self.self_attention(query, query, query, need_weights=False)[0]
        states = states + self.cross_attention(self.norm_cross(states), memory, memory, need_weights=False)[0]
        return states + self.mlp(self.norm_mlp(states))


class PredictiveState(nn.Module):
    def __init__(self, video_dim=2048, width=512, layers=(8, 17, 27), grid=14,
                 horizons=2, cameras=2, queries_per_camera=8, depth=3, heads=8):
        super().__init__()
        assert cameras == 2 and width % heads == 0
        self.layers, self.grid = tuple(layers), grid
        self.horizons, self.cameras = horizons, cameras
        self.per_camera, self.width = queries_per_camera, width
        self.input = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, width))
        self.layer_embedding = nn.Parameter(torch.randn(len(layers), width) * .02)
        self.camera_embedding = nn.Parameter(torch.randn(cameras, width) * .02)
        self.spatial_embedding = nn.Parameter(torch.randn(grid * grid, width) * .02)
        self.horizon_embedding = nn.Parameter(torch.randn(horizons, width) * .02)
        self.queries = nn.Parameter(torch.randn(horizons, cameras, queries_per_camera, width) * .02)
        self.blocks = nn.ModuleList([StateBlock(width, heads) for _ in range(depth)])
        self.output_norm = nn.LayerNorm(width)

    def forward(self, features):
        # Only current-observation-pass video tensors are accepted, never a dataset item.
        assert all(isinstance(k, int) for k in features)
        memories = []
        for index, layer in enumerate(self.layers):
            spatial = current_camera_tokens(features[layer], self.grid)
            spatial = self.input(spatial.float())
            spatial = spatial + self.layer_embedding[index] + self.camera_embedding[None, :, None]
            spatial = spatial + self.spatial_embedding[None, None]
            memories.append(spatial.flatten(1, 2))
        memory = torch.cat(memories, dim=1)
        queries = self.queries + self.horizon_embedding[:, None, None]
        queries = queries + self.camera_embedding[None, :, None]
        states = queries.flatten(0, 2)[None].expand(memory.shape[0], -1, -1)
        for block in self.blocks:
            states = block(states, memory)
        return self.output_norm(states)


class FieldDecoder(nn.Module):
    def __init__(self, width, teacher_dim, cameras=2, teacher_grid=8, heads=8):
        super().__init__()
        self.cameras, self.grid = cameras, teacher_grid
        self.queries = nn.Parameter(torch.randn(cameras * teacher_grid**2, width) * .02)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0, batch_first=True)
        self.output = nn.Linear(width, teacher_dim)

    def forward(self, states):
        queries = self.queries[None].expand(states.shape[0], -1, -1)
        values = queries + self.attention(queries, self.norm(states), self.norm(states), need_weights=False)[0]
        values = self.output(values)
        return values.reshape(states.shape[0], self.cameras, self.grid**2, values.shape[-1])


class SupervisionHeads(nn.Module):
    """Removed at inference. Separate target/horizon heads read the same action-facing state."""
    def __init__(self, width=512, teacher_dim=1024, horizons=2, cameras=2,
                 queries_per_camera=8, teacher_grid=8, heads=8):
        super().__init__()
        self.horizons = horizons
        self.group_size = cameras * queries_per_camera
        self.absolute = nn.ModuleList([FieldDecoder(width, teacher_dim, cameras, teacher_grid, heads) for _ in range(horizons)])
        self.delta = nn.ModuleList([FieldDecoder(width, teacher_dim, cameras, teacher_grid, heads) for _ in range(horizons)])

    def forward(self, states):
        assert states.shape[1] == self.horizons * self.group_size
        groups = states.split(self.group_size, dim=1)
        return dict(absolute=torch.stack([head(group) for head, group in zip(self.absolute, groups)], dim=1),
                    delta=torch.stack([head(group) for head, group in zip(self.delta, groups)], dim=1))


class StateActionExpert(nn.Module):
    """Original action DiT/FM/positions/sampler; compact states supply all visual memory."""
    def __init__(self, native_action_head, predictor, video_dim=2048):
        super().__init__()
        self.native, self.predictor = native_action_head, predictor
        self.memory_projection = nn.Linear(predictor.width, video_dim)

    def memory(self, features):
        states = self.predictor(features)
        context = self.memory_projection(states)
        return states, context.to(next(self.native.parameters()).dtype)

    def forward(self, features, actions, mask, proprio, repeats=4):
        states, context = self.memory(features)
        loss = self.native(context.repeat_interleave(repeats, 0), actions.repeat_interleave(repeats, 0),
            mask.repeat_interleave(repeats, 0), proprio.repeat_interleave(repeats, 0))
        return loss, states

    @torch.no_grad()
    def predict_action(self, features, proprio):
        _, context = self.memory(features)
        return self.native.predict_action(context, proprio)
