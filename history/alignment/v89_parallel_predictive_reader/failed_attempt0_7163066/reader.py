"""Predictive states are an extra attention response, never replacement memory.

The original 784-token attention, query positions, and normalization are untouched.
An independently normalized cross-attention branch reads the predicted states and
adds its response before the original block's final dropout/residual. Its output
projection starts at zero. There is no additional zero gate (which would make the
initial path unable to learn). This is a new adaptation, not an ARPS reproduction.
"""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class StateResponse(nn.Module):
    def __init__(self, query_dim, state_dim=512, width=256, heads=8):
        super().__init__()
        assert width % heads == 0
        self.heads, self.width = heads, width
        self.query_norm = nn.LayerNorm(query_dim)
        self.state_norm = nn.LayerNorm(state_dim)
        self.query = nn.Linear(query_dim, width, bias=False)
        self.key = nn.Linear(state_dim, width, bias=False)
        self.value = nn.Linear(state_dim, width, bias=False)
        self.output = nn.Linear(width, query_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, query, states):
        assert query.ndim == states.ndim == 3
        assert query.shape[0] % states.shape[0] == 0
        # Native loss repeats the whole batch, rather than interleaving examples.
        states = states.repeat(query.shape[0] // states.shape[0], 1, 1)
        q = self.query(self.query_norm(query.float()))
        kv = self.state_norm(states.float())
        k, v = self.key(kv), self.value(kv)
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, self.width // self.heads).transpose(1, 2)
        response = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), dropout_p=0)
        response = response.transpose(1, 2).reshape(query.shape[0], query.shape[1], self.width)
        return self.output(response)


class ParallelPredictiveReader(nn.Module):
    def __init__(self, query_dims, state_dim=512, width=256, heads=8):
        super().__init__()
        assert len(query_dims) == 8
        self.branches = nn.ModuleList([StateResponse(d, state_dim, width, heads) for d in query_dims])
        self._states = None
        self._handles = []
        self.trace = []

    def install(self, native):
        assert not self._handles
        blocks = native.model.transformer_blocks
        assert len(blocks) == 16 and native.model.config.interleave_self_attention
        for i in range(8):
            def add_response(module, args, kwargs, output, index=i):
                if self._states is None:
                    return output
                query = args[0] if args else kwargs['hidden_states']
                memory = kwargs['encoder_hidden_states']
                assert memory.shape[1:] == (784, 2048)
                assert self._states.shape[1:] == (32, 512)
                assert query.shape[-1] == self.branches[index].query.in_features
                delta = self.branches[index](query, self._states).to(output.dtype)
                self.trace.append(dict(reader=index, query_length=query.shape[1],
                    query_batch=query.shape[0], native_memory_tokens=memory.shape[1],
                    predicted_state_tokens=self._states.shape[1]))
                return output + delta
            self._handles.append(blocks[2 * i].attn1.register_forward_hook(add_response, with_kwargs=True))

    def remove(self):
        assert self._states is None
        for handle in self._handles:
            handle.remove()
        self._handles = []

    @contextmanager
    def routed(self, states):
        assert self._states is None and self._handles
        assert states.ndim == 3 and states.shape[1:] == (32, 512)
        self._states = states
        self.trace = []
        try:
            yield
        finally:
            self._states = None
