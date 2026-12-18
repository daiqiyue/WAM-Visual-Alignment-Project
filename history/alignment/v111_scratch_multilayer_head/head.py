"""Train every new head parameter; reuse the vendored action FM and sampler.

Each selected video layer retains all784 native spatial/time/view positions.
The input can contain an upstream S-VAM-fused layer of the same shape, but
actual S-VAM integration/control is a separate uncompleted qualification.
"""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'phase1/vendor/DiT4DiT'))
from DiT4DiT.model.modules.action_model.ActionDiT import FlowmatchingActionHead, DiTConfig
from v82_action_head_contract.head import FP32MasterNative

LAYERS = (8, 17, 27)


class ScratchMultiLayerHead(nn.Module):
    def __init__(self, width=160, *, seed=111000, video_dim=2048, blocks=16, heads=None):
        super().__init__()
        heads = heads or ({192:3, 160:5, 128:2, 96:3, 64:2, 32:4}[width])
        assert width % heads == 0 and blocks == 16
        self.width, self.video_dim, self.layers = width, video_dim, LAYERS
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            key = f'v111_scratch_{width}_{heads}'
            DiTConfig[key] = dict(input_embedding_dim=width, num_attention_heads=heads, attention_head_dim=width//heads)
            cfg = NS(hidden_size=width, action_model_type=key,
                diffusion_model_cfg=dict(num_layers=blocks, output_dim=width, cross_attention_dim=width,
                    dropout=.2, final_dropout=True, interleave_self_attention=True,
                    norm_type='ada_norm', positional_embeddings=None),
                action_dim=8, action_horizon=8, future_action_window_size=7,
                num_inference_timesteps=4, state_dim=16, add_pos_embed=True, max_seq_len=1024,
                noise_beta_alpha=1.5, noise_beta_beta=1., noise_s=.999, num_timestep_buckets=1000)
            raw = FlowmatchingActionHead(NS(framework=NS(action_model=cfg))).to(dtype=torch.bfloat16)
            self.native = FP32MasterNative(raw)
            self.projection = nn.Linear(video_dim, width)
            self.layer_embedding = nn.Parameter(torch.randn(3, width)*.02)
            self.time_embedding = nn.Parameter(torch.randn(2, width)*.02)
            self.row_embedding = nn.Parameter(torch.randn(14, width)*.02)
            self.view_embedding = nn.Parameter(torch.randn(2, width)*.02)
            self.column_embedding = nn.Parameter(torch.randn(14, width)*.02)
        assert all(p.requires_grad and p.dtype == torch.float32 for p in self.parameters())

    def memory(self, features):
        assert all(layer in features for layer in self.layers)
        batch = features[17].shape[0]
        position = (self.time_embedding[:,None,None,None,:] + self.row_embedding[None,:,None,None,:]
                    + self.view_embedding[None,None,:,None,:] + self.column_embedding[None,None,None,:,:])
        position = position.reshape(1,784,self.width)
        values = []
        for index, layer in enumerate(self.layers):
            value = features[layer]
            assert tuple(value.shape) == (batch,784,self.video_dim), (layer, value.shape)
            normalized = F.layer_norm(value.float(), (self.video_dim,))
            projected = self.projection(normalized)
            values.append(projected + position + self.layer_embedding[index])
        return torch.cat(values,dim=1).to(self.native.dtype)

    def forward(self, features, actions, mask, state, *, repeats=4):
        memory = self.memory(features)
        dtype = self.native.dtype
        return self.native(memory.repeat_interleave(repeats,0), actions.to(dtype).repeat_interleave(repeats,0),
            mask.float().repeat_interleave(repeats,0), state.to(dtype).repeat_interleave(repeats,0))

    @torch.no_grad()
    def predict_action(self, features, state):
        return self.native.predict_action(self.memory(features), state.to(self.native.dtype))

    def contract(self):
        count = sum(p.numel() for p in self.parameters())
        return dict(layers=list(self.layers),video_dim=self.video_dim,width=self.width,
            video_tokens_each_layer=784,total_memory_tokens=2352,blocks=16,cross_attention_readers=8,
            all_parameters=count,trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
            master_dtype='FP32',native_computation_dtype='BF16',random_initialization=True,
            pretrained_action_weights_loaded=False,action_positions=list(range(8)),proprio_query_separate=True,
            input_normalization='Per-token FP32 LayerNorm before shared trainable projection',
            memory_position_layout='layer,time,row,view,column; native T1 is a latent group, not a single RGB frame',
            raw_video_latent_RGB_groups=[[0],[2,4,6,8]],native_action_horizon=8,native_action_dim=8,
            physical_action_dim=7,inference_FM_steps=4,
            compatibility='Same-shape upstream AGRA/S-VAM representations accepted; full integration/closed-loop unverified')
