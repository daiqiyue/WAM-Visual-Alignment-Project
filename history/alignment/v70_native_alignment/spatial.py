"""Loss-only coordinates; never replaces or normalizes policy memory."""
import torch
from torch import nn
from torch.nn import functional as F


def teacher_grid(resize=292,crop=256,field_grid=8,device=None):
    assert resize>=crop>0
    start=(resize-crop)//2
    centers=start+(torch.arange(field_grid,device=device,dtype=torch.float32)+.5)*(crop/field_grid)
    coordinates=2*centers/resize-1
    yy,xx=torch.meshgrid(coordinates,coordinates,indexing='ij')
    return torch.stack([xx,yy],dim=-1)


def native_teacher_field(value,resize=292,crop=256,field_grid=8):
    b,n,d=value.shape;assert n==784
    # Native time,row,camera,column -> B*time*camera,channel,row,column.
    images=value.reshape(b,2,14,2,14,d).permute(0,1,3,5,2,4).reshape(b*4,d,14,14).float()
    grid=teacher_grid(resize,crop,field_grid,value.device)[None].expand(b*4,-1,-1,-1)
    aligned=F.grid_sample(images,grid,mode='bilinear',padding_mode='border',align_corners=False)
    return aligned.reshape(b,2,2,d,field_grid**2).permute(0,1,2,4,3)


class NativeTeacherProjector(nn.Module):
    """A teacher readout on H17, not an action-facing bottleneck."""
    def __init__(self,video_dim=2048,teacher_dim=1024,resize=292,crop=256,field_grid=8):
        super().__init__();self.resize=resize;self.crop=crop;self.field_grid=field_grid
        self.norm=nn.LayerNorm(video_dim,elementwise_affine=False)
        self.linear=nn.Linear(video_dim,teacher_dim)

    def inputs(self,value):
        return self.norm(native_teacher_field(value,self.resize,self.crop,self.field_grid))

    def forward(self,value):return self.linear(self.inputs(value))
