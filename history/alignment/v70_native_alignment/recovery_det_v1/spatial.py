from functools import lru_cache
import torch
from torch.nn import functional as F
from ..spatial import teacher_grid


@lru_cache(maxsize=16)
def weights(resize,crop,field_grid):
    # Construct constant interpolation weights on CPU; no CUDA scatter/atomic
    # backward is needed. Coordinates match align_corners=False grid_sample.
    coordinate=teacher_grid(resize,crop,field_grid)[0,:,0]
    position=((coordinate+1)*14-1)/2
    matrix=torch.zeros(field_grid,14,dtype=torch.float32)
    for j,p in enumerate(position):
        low=int(torch.floor(p));fraction=float(p-low)
        matrix[j,max(0,min(13,low))]+=1-fraction
        matrix[j,max(0,min(13,low+1))]+=fraction
    return matrix


def native_teacher_field(value,resize=292,crop=256,field_grid=8):
    b,n,d=value.shape;assert n==784
    previous=torch.backends.cuda.matmul.allow_tf32
    if value.is_cuda:torch.backends.cuda.matmul.allow_tf32=False
    try:
        with torch.autocast(value.device.type,enabled=False):
            images=value.reshape(b,2,14,2,14,d).permute(0,1,3,5,2,4).reshape(b*4,d,14,14).float()
            matrix=weights(resize,crop,field_grid).to(value.device)
            width=F.linear(images,matrix)
            aligned=F.linear(width.transpose(-1,-2),matrix).transpose(-1,-2)
            return aligned.reshape(b,2,2,d,field_grid**2).permute(0,1,2,4,3)
    finally:
        if value.is_cuda:torch.backends.cuda.matmul.allow_tf32=previous
