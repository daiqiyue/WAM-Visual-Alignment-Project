"""Frozen DINOv3 real-future CLS; deduplicated by actual frame/camera identity."""
import hashlib
import json
from pathlib import Path

import torch
from transformers import DINOv3ViTModel

from .teachers import normalize_views

ROOT=Path(__file__).resolve().parents[2]


class FutureCLSTeacher:
    def __init__(self,data_identity):
        self.model,info=DINOv3ViTModel.from_pretrained(str(ROOT/'alignment/assets/facebook/dinov3-vitb16-pretrain-lvd1689m'),local_files_only=True,torch_dtype=torch.bfloat16,output_loading_info=True)
        assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys'),info
        self.model.eval().requires_grad_(False).cuda()
        self.identity={'teacher_revision':'5931719e67bbdb9737e363e781fb0c67687896bc','data_identity':data_identity,
                       'preprocessing':'same per-camera 224x224 policy RGB (INTER_AREA), ImageNet normalization; no cross-camera resize',
                       'representation':'final normalized CLS, not registers or mean of patch tokens'}
        self.path=ROOT/'alignment/cache/dinov3_real_future_cls.pt';self.path.parent.mkdir(parents=True,exist_ok=True)
        self.cache={}
        if self.path.exists():
            payload=torch.load(self.path,weights_only=False,map_location='cpu');assert payload['identity']==self.identity
            self.cache=payload['frames']

    @torch.no_grad()
    def targets(self,window):
        assert window['split']=='train','Validation/OOD must not enter the training teacher cache'
        rgb=window['future_rgb'];x=normalize_views(rgb);keys=[];missing=[]
        for t,offset in enumerate([2,4,6,8]):
            for v in range(2):
                key=f"episode{window['episode_index']}:frame{window['current_index']+offset}:camera{v}"
                digest=hashlib.sha256(rgb[t,:,224*v:224*(v+1)].tobytes()).hexdigest()
                keys.append((key,digest))
                if key in self.cache:assert self.cache[key]['rgb_sha256']==digest,'Future-frame cache pairing changed'
                else:missing.append((key,digest,x[v,t]))
        if missing:
            batch=torch.stack([row[2] for row in missing])
            with torch.autocast('cuda',dtype=torch.bfloat16):out=self.model(pixel_values=batch).last_hidden_state[:,0]
            assert out.shape==(len(missing),768) and torch.isfinite(out).all()
            for (key,digest,_),feature in zip(missing,out):self.cache[key]={'rgb_sha256':digest,'CLS':feature.detach().half().cpu()}
            temp=self.path.with_suffix('.partial');torch.save({'identity':self.identity,'frames':self.cache},temp);temp.replace(self.path)
        result=torch.stack([self.cache[key]['CLS'] for key,_ in keys])[None].cuda().float()
        assert not result.requires_grad and all(p.grad is None for p in self.model.parameters())
        return result
