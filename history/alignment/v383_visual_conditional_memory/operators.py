"""Use current DINO structure to predict a residual over the clean pose centre."""

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from v375_current_spatial_envelope import spatial
from v376_spatial_band_causality.probe import packed, with_current
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory.operators import BANDS, band_distance


ASSET = Path(__file__).resolve().parents[1]/"assets/facebook/dinov2-with-registers-base"


class Descriptor:
    def __init__(self):
        from transformers import Dinov2WithRegistersModel

        model, receipt = Dinov2WithRegistersModel.from_pretrained(
            str(ASSET),local_files_only=True,output_loading_info=True)
        assert not receipt["missing_keys"] and not receipt["unexpected_keys"]
        self.model = model.eval().requires_grad_(False).cuda()
        self.prefix = 1 + self.model.config.num_register_tokens

    @torch.no_grad()
    def __call__(self,current):
        raw = np.stack((current.image,current.wrist_image))
        frames = torch.as_tensor(raw,device="cuda").permute(0,3,1,2).float()/255
        x = F.interpolate(frames,(224,224),mode="bilinear",align_corners=False)
        x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            tokens = self.model(pixel_values=x).last_hidden_state[:,self.prefix:]
        assert tokens.shape == (2,256,768)
        pool = F.avg_pool2d(tokens.float().reshape(2,16,16,768).permute(0,3,1,2),8)
        cells = pool.permute(0,2,3,1).reshape(2,4,768)
        centred = cells-cells.mean(1,keepdim=True)
        return F.normalize(centred.flatten(),dim=0)


def squared_distance(a,b):
    return (a.square().sum(-1,keepdim=True)+b.square().sum(-1)-2*(a@b.T)).clamp_min(0)


def normalized_pose(row,pose):
    return (condition.encode(pose)-row["pose_mean"])/row["pose_scale"]


def joint_key(row,pose,vision,visual_scale):
    current = normalized_pose(row,pose)
    return torch.cat((current/math.sqrt(current.shape[-1]),vision*visual_scale),dim=-1)


def design(keys,nodes,bandwidth):
    radius = squared_distance(keys,nodes)
    values = (-radius/bandwidth).exp()
    return torch.cat((torch.ones_like(values[...,:1]),values),dim=-1)


def fit(row,poses,vision,current,held_poses,held_vision):
    pose_centre,_ = condition.predict(row,poses)
    residual = current-pose_centre
    visual_distance = squared_distance(vision,vision)
    visual_scale = visual_distance.flatten().sort().values[visual_distance.numel()//2].clamp_min(.05).rsqrt()
    keys = joint_key(row,poses,vision,visual_scale)
    nodes = condition.landmarks(keys,condition.MODES)
    gaps = squared_distance(nodes,nodes)
    gaps.fill_diagonal_(float("inf"))
    width = gaps.min(-1).values.sort().values[(len(nodes)-1)//2].clamp_min(.05)
    a = design(keys,nodes,width)
    prior = torch.eye(a.shape[1],device=a.device) * condition.RIDGE
    prior[0,0] = 0.
    w = torch.linalg.solve(a.T@a+prior,a.T)@residual.flatten(1)
    held = joint_key(row,held_poses,held_vision,visual_scale)
    support = squared_distance(held,keys).min(-1).values.sqrt().max(1).values
    limit = torch.quantile(support,.95,interpolation="higher")
    result = dict(weights=w.view((-1,)+current.shape[1:]),keys=keys,nodes=nodes,
                  visual_scale=visual_scale,bandwidth=width,limit=limit)
    assert all(torch.isfinite(x).all() for x in result.values()) and limit>0
    return result


def centre(row,residual,pose,appearance):
    original,distance = condition.predict(row,pose)
    support = bool(distance<=row["support_limit"])
    if not support:
        return original,original,False,False
    key = joint_key(row,pose,appearance,residual["visual_scale"])
    nearest = squared_distance(key[None],residual["keys"]).min().sqrt()
    visual_support = bool(nearest<=residual["limit"])
    if not visual_support:
        return original,original,True,False
    delta = design(key[None],residual["nodes"],residual["bandwidth"]) @ residual["weights"].flatten(1)
    return original,original+delta.reshape(original.shape),True,True


def transform(memory,modes,coeff,row,target,supported):
    if not supported:
        return memory,[0,0,0]
    delta = coeff-target
    ratio = (row["limit"]/band_distance(delta,row["spread"]).clamp_min(1e-8)).clamp(max=1.)
    count = (ratio<1.).sum((0,1)).tolist()
    if not any(count):
        return memory,count
    shift = torch.cat([(ratio[...,i,None,None]-1.)*delta[...,select,:]
                       for i,select in enumerate(BANDS)],dim=-2)
    indices = spatial.POSITIONS.to(modes.device).reshape(-1)
    updated = with_current(memory,packed(memory,indices)+modes@shift,indices)
    return updated,count


def fixture():
    torch.set_num_threads(1)
    x = torch.tensor([[1.,0.],[0.,2.]])
    y = torch.tensor([[2.,0.],[0.,0.]])
    torch.testing.assert_close(squared_distance(x,y),torch.tensor([[1.,1.],[8.,4.]]),rtol=0,atol=0)
    p = dict(pose_mean=torch.zeros(6),pose_scale=torch.ones(6),fit_poses=torch.zeros(1,6),
             landmarks=torch.zeros(1,6),bandwidth=torch.tensor(1.),weights=torch.zeros(2,1),
             bias=torch.zeros(1),support_limit=torch.tensor(0.))
    raw,adjusted,ok,visual = centre(p,{},torch.zeros(3),torch.zeros(2))
    assert not ok and not visual and raw is adjusted
    p["support_limit"] = torch.tensor(5.)
    residual = dict(nodes=torch.zeros(1,8),keys=torch.zeros(1,8),weights=torch.ones(2,1),
                    visual_scale=torch.tensor(1.),bandwidth=torch.tensor(1.),limit=torch.tensor(3.))
    raw,adjusted,ok,visual = centre(p,residual,torch.zeros(3),torch.zeros(2))
    assert ok and visual and not torch.equal(raw,adjusted)
    residual["limit"] = torch.tensor(0.)
    raw,adjusted,ok,visual = centre(p,residual,torch.zeros(3),torch.zeros(2))
    assert ok and not visual and raw is adjusted
