"""Multi-depth residual readout preserving the released head at initialization."""
import torch
from torch import nn
from v6.readout import MultiLayerActionHead, LAYERS

class ResidualBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,128),
            nn.SiLU(),nn.Linear(128,2048)) for _ in LAYERS])
        for module in self.adapters:
            nn.init.zeros_(module[-1].weight);nn.init.zeros_(module[-1].bias)

    def forward(self,features):
        base=features[17]
        return [base+module(features[layer].float()).to(base.dtype)
                for layer,module in zip(LAYERS,self.adapters)]

class WarmHead(MultiLayerActionHead):
    @torch.no_grad()
    def predict_action(self,memories,state):
        dtype=self.native.dtype
        with self.routed([m.to(dtype) for m in memories]):
            return self.native.predict_action(memories[0].to(dtype),state.to(dtype))
