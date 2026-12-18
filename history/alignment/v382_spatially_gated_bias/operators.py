"""Use spatial evidence before moving the camera-level channel mean."""

import torch

from v375_current_spatial_envelope import spatial
from v376_spatial_band_causality.probe import packed, with_current
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory.operators import BANDS, band_distance


def transform(memory, modes, coeff, row, proprio, bands=(0,1,2)):
    assert tuple(bands)==(0,1,2)
    pose = torch.as_tensor(proprio,dtype=torch.float32,device=modes.device)
    center,distance = condition.predict(row,pose)
    if not bool(distance<=row["support_limit"]):
        return memory,[0,0,0],False
    gap = coeff-center
    radius = band_distance(gap,row["spread"])
    fraction = (row["limit"]/radius.clamp_min(1e-8)).clamp(max=1.)
    active = fraction<1.
    active[...,0] &= active[...,1:].any(-1)
    counts = active.sum((0,1)).tolist()
    if not any(counts):
        return memory,counts,True
    delta = torch.cat([torch.where(active[...,i,None,None],fraction[...,i,None,None]-1.,0.)
                       * gap[...,select,:] for i,select in enumerate(BANDS)],dim=-2)
    indices = spatial.POSITIONS.to(modes.device).reshape(-1)
    updated = with_current(memory,packed(memory,indices)+modes @ delta,indices)
    return updated,counts,True


def fixture():
    from v380_multiband_state_memory import operators as reference

    torch.set_num_threads(1)
    modes = reference.basis("cpu")
    shape = (8,2,25,2048)
    pose = torch.zeros(4)
    row = dict(pose_mean=torch.zeros(8),pose_scale=torch.ones(8),landmarks=torch.zeros(1,8),
               bandwidth=torch.tensor(1.),weights=torch.zeros(2,*shape),bias=torch.zeros(shape),
               fit_poses=torch.zeros(1,8),support_limit=torch.tensor(2.),spread=torch.ones(shape),
               limit=torch.full((8,2,3),.03))
    memory = [torch.full((1,784,2048),.5,dtype=torch.bfloat16) for _ in range(8)]
    coeff = spatial.project(memory,modes)
    old, old_count, _ = reference.transform(memory,modes,coeff,row,pose)
    new, new_count, support = transform(memory,modes,coeff,row,pose)
    assert old is not memory and old_count == [16,0,0]
    assert new is memory and new_count == [0,0,0] and support
    mask = spatial.POSITIONS[1]
    memory[6][0,mask] += (modes[:,6,None]*20).to(torch.bfloat16)
    coeff = spatial.project(memory,modes)
    new,cnt,ok = transform(memory,modes,coeff,row,pose)
    assert ok and cnt[:2]==[1,1]
    assert all(torch.equal(a[:,392:],b[:,392:]) for a,b in zip(memory,new,strict=True))
    assert all(torch.equal(a,b) for j,(a,b) in enumerate(zip(memory,new,strict=True)) if j!=6)
    assert torch.equal(memory[6][:,spatial.POSITIONS[0]],new[6][:,spatial.POSITIONS[0]])
