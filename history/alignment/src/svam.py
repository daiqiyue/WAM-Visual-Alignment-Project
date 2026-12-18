"""S-VAM Cosmos adaptation: factorized decouplers and residual query fusion.

The official S-VAM paper/code supplies the architecture pattern, not these weights.
Cosmos has two latent time groups and a 14x28 grid; teachers have five RGB times
and two 16x16 grids. Camera seams are split before interpolation. Temporal lifting
repeats group zero at t=0 and group one at t=1..4, with learned RGB-time embeddings.
"""
import torch
from torch import nn
from torch.nn import functional as F


def video_to_rgb_grid(features):
    b, n, c=features.shape
    assert n==2*14*28
    x=features.reshape(b,2,14,28,c)
    x=torch.stack([x[:,:,:,:14],x[:,:,:,14:]],dim=2)  # B,L,V,H,W,C
    x=x.permute(0,1,2,5,3,4).reshape(b*2*2,c,14,14)
    x=F.interpolate(x,size=(16,16),mode='bilinear',align_corners=False)
    x=x.reshape(b,2,2,c,16,16).permute(0,1,2,4,5,3)
    return x[:,[0,1,1,1,1]].reshape(b,5,2,256,c)


class FactorizedBlock(nn.Module):
    def __init__(self,width=256):
        super().__init__()
        self.spatial=nn.TransformerEncoderLayer(width,4,4*width,dropout=0,batch_first=True,norm_first=True)
        self.temporal=nn.TransformerEncoderLayer(width,4,4*width,dropout=0,batch_first=True,norm_first=True)

    def forward(self,x):
        b,t,v,p,c=x.shape
        x=self.spatial(x.reshape(b*t*v,p,c)).reshape(b,t,v,p,c)
        x=x.permute(0,2,3,1,4)
        x=self.temporal(x.reshape(b*v*p,t,c)).reshape(b,v,p,t,c)
        return x.permute(0,3,1,2,4).contiguous()


class Decoupler(nn.Module):
    def __init__(self,target_dim,width=256,layers=2):
        super().__init__()
        self.video_in=nn.Linear(2048,width)
        self.reference_in=nn.Linear(target_dim,width)
        self.join=nn.Linear(2*width,width)
        self.time=nn.Parameter(torch.randn(1,5,1,1,width)*0.02)
        self.view=nn.Parameter(torch.randn(1,1,2,1,width)*0.02)
        self.space=nn.Parameter(torch.randn(1,1,1,256,width)*0.02)
        self.blocks=nn.ModuleList([FactorizedBlock(width) for _ in range(layers)])
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,target_dim))

    def forward(self,features,current_reference):
        assert current_reference.shape[1:4]==(1,2,256),'Reference must contain only current RGB time'
        # Resize frozen inputs before trainable layers: no nondeterministic
        # CUDA bilinear backward is needed for the decoupler parameters.
        video=self.video_in(video_to_rgb_grid(features.float()))
        ref=self.reference_in(current_reference.float()).expand(-1,5,-1,-1,-1)
        x=self.join(torch.cat([video,ref],dim=-1))+self.time+self.view+self.space
        for block in self.blocks:x=block(x)
        return self.output(x)


class Decouplers(nn.Module):
    def __init__(self):
        super().__init__();self.semantic=Decoupler(768);self.geometry=Decoupler(3072)

    def forward(self,features,references):
        return {name:getattr(self,name)(features,references[name]) for name in ['semantic','geometry']}


class QueryFusion(nn.Module):
    """Compact QFormer context, injected into original policy tokens as a residual."""
    def __init__(self,width=256,queries=64):
        super().__init__()
        self.context=nn.Linear(2048+768+3072,width)
        self.queries=nn.Parameter(torch.randn(1,queries,width)*0.02)
        self.cross=nn.MultiheadAttention(width,4,batch_first=True)
        self.self_block=nn.TransformerEncoderLayer(width,4,4*width,dropout=0,batch_first=True,norm_first=True)
        self.read=nn.Linear(2048,width)
        self.distribute=nn.MultiheadAttention(width,4,batch_first=True)
        self.output=nn.Linear(width,2048)
        # Retains exact original conditioning at initialization, including token count.
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,features,predicted):
        original=features.float()
        spatial=video_to_rgb_grid(original)
        context=self.context(torch.cat([spatial,predicted['semantic'],predicted['geometry']],dim=-1).flatten(1,3))
        q=self.queries.expand(features.shape[0],-1,-1)
        q=self.self_block(q+self.cross(q,context,context,need_weights=False)[0])
        distributed=self.distribute(self.read(original),q,q,need_weights=False)[0]
        return original+self.output(distributed)
