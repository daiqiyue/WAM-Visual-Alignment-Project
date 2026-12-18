"""AGRA targets: real RGB group references, per-camera patches, no policy input."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Dinov2WithRegistersModel

ROOT=Path(__file__).resolve().parents[2]


class PatchProjector(nn.Module):
    def __init__(self):
        super().__init__();self.projection=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,768))
    def forward(self,hidden):return self.projection(hidden.float())


class RealPatchTeacher:
    def __init__(self,data_identity,out):
        self.model,info=Dinov2WithRegistersModel.from_pretrained(str(ROOT/'alignment/assets/facebook/dinov2-with-registers-base'),local_files_only=True,output_loading_info=True)
        assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys'),info
        self.model.eval().requires_grad_(False).cuda()
        self.identity={'teacher_revision':'a1d738ccfa7ae170945f210395d99dde8adb1805','representation':'DINOv2 ViT-B/14 registers, final normalized patches',
                       'data_identity':data_identity,'input_hw':[448,448],'input':'real recorded RGB, each camera resized separately with bilinear align_corners=False',
                       'normalize':'ImageNet','patch_grid':[32,32],'aligned_grid_per_camera':[14,14],
                       'RGB_offsets_for_latent_groups':[0,2],'group_rule':'first corresponding RGB frame, paper Eq.3',
                       'camera_order':['external','wrist'],'mask':'all 784 tokens valid; no padded spatial locations'}
        Path(out).mkdir(parents=True,exist_ok=True)
        (Path(out)/'teacher_load_audit.json').write_text(json.dumps({**self.identity,'loading_info':info},indent=2)+'\n')
        self.path=ROOT/'alignment/cache/dinov2_real_patches448_aligned14.pt';self.path.parent.mkdir(parents=True,exist_ok=True)
        self.cache={}
        if self.path.exists():
            payload=torch.load(self.path,weights_only=False,map_location='cpu');assert payload['identity']==self.identity
            self.cache=payload['frames']

    @torch.no_grad()
    def targets(self,window,data):
        assert window['split']=='train','Validation/OOD must not enter the training teacher cache'
        _,frames=data.episode(window['episode_index']);keys=[];missing=[]
        assert np.array_equal(frames['image'][window['current_index']],window['current'].image)
        for offset in [0,2]:
            for v,camera in enumerate(['image','wrist_image']):
                rgb=frames[camera][window['current_index']+offset]
                key=f"episode{window['episode_index']}:frame{window['current_index']+offset}:camera{v}"
                digest=hashlib.sha256(rgb.tobytes()).hexdigest();keys.append(key)
                if key in self.cache:assert self.cache[key]['rgb_sha256']==digest
                else:missing.append((key,digest,rgb))
        if missing:
            x=torch.from_numpy(np.stack([r[2] for r in missing]).copy()).permute(0,3,1,2).cuda().float()/255
            x=F.interpolate(x,size=(448,448),mode='bilinear',align_corners=False)
            x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=self.model(pixel_values=x).last_hidden_state[:,1+self.model.config.num_register_tokens:]
            assert output.shape[1:]==(1024,768)
            # Each item is one camera/frame. Interpolation cannot cross a seam.
            patches=output.float().reshape(-1,32,32,768).permute(0,3,1,2)
            patches=F.interpolate(patches,size=(14,14),mode='bilinear',align_corners=False).permute(0,2,3,1)
            for (key,digest,_),feature in zip(missing,patches):self.cache[key]={'rgb_sha256':digest,'patches':feature.to(dtype=torch.bfloat16,device='cpu')}
            temp=self.path.with_suffix('.partial');torch.save({'identity':self.identity,'frames':self.cache},temp);temp.replace(self.path)
        views=torch.stack([self.cache[k]['patches'] for k in keys]).reshape(2,2,14,14,768)
        joined=torch.cat([views[:,0],views[:,1]],dim=2)  # T,H,W_external+W_wrist,C
        result=joined.reshape(1,784,768).cuda().float()
        assert not result.requires_grad and torch.isfinite(result).all()
        return result
