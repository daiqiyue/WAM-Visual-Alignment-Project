"""Fresh native action DiT with a depth-specific visual-memory route.

Eight cross-attention layers read eight different post-block Cosmos tensors.
The shared four-layer bridge is a declared compact adaptation, not an official
AGRA implementation. Native action positions, state encoder and FM stay intact.
"""
from contextlib import contextmanager
import hashlib
import torch
from torch import nn

LAYERS = (0, 4, 8, 12, 15, 19, 23, 27)

def tensor_digest(module):
    sha = hashlib.sha256()
    for name, value in module.state_dict().items():
        sha.update(name.encode())
        sha.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()

class MultiDepthBridge(nn.Module):
    def __init__(self, video_dim=2048, width=256, depth=4, heads=8):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, width))
        # Shared across depth; never concatenate different video depths as time.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, width*4, dropout=0,
                                       batch_first=True, norm_first=True)
            for _ in range(depth)])
        self.output = nn.Linear(width, video_dim)

    def forward(self, features):
        memories = []
        for feature in features:
            x = self.input(feature.float())
            for block in self.blocks:
                x = block(x)
            memories.append(self.output(x))
        return memories

class MultiLayerActionHead(nn.Module):
    def __init__(self, native, bridge=None):
        super().__init__()
        self.native = native
        self.bridge = bridge if bridge is not None else MultiDepthBridge()
        self._memories = None
        self.routing_trace = []
        self._handles = []
        assert native.model.config.interleave_self_attention
        assert len(native.model.transformer_blocks) == 16
        for j in range(8):
            def route(module, args, kwargs, index=j):
                assert self._memories is not None, 'Missing explicit multi-depth context'
                memory = self._memories[index]
                original = kwargs['encoder_hidden_states']
                assert memory.shape == original.shape
                kwargs['encoder_hidden_states'] = memory
                self.routing_trace.append(index)
                return args, kwargs
            handle = native.model.transformer_blocks[2*j].register_forward_pre_hook(route, with_kwargs=True)
            self._handles.append(handle)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @contextmanager
    def routed(self, memories):
        assert self._memories is None and len(memories) == 8
        self._memories = memories
        self.routing_trace = []
        try:
            yield
        finally:
            self._memories = None

    def forward(self, memories, actions, mask, state, repeats=4):
        context = [m.repeat(repeats, 1, 1) for m in memories]
        with self.routed(context):
            return self.native(context[0], actions.repeat(repeats, 1, 1),
                               mask.repeat(repeats, 1, 1), state.repeat(repeats, 1, 1))

    @torch.no_grad()
    def predict_action(self, memories, state):
        # New head parameters, training actions and sampled action noise are FP32;
        # CUDA autocast still performs its matrix products in BF16.
        memories = [m.float() for m in memories]
        with self.routed(memories):
            return self.native.predict_action(memories[0], state)
