"""Frozen clean-frame targets with bounded RAM cache and no feature-file writes."""
from collections import OrderedDict
import hashlib
import json
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig,AutoModel,AutoImageProcessor,DINOv3ViTModel
from safetensors import safe_open
from v6.teachers import arrange_patches,identity_hash
from .common import ROOT

class Teacher:
    def __init__(self,kind,check_reference=False):
        assert kind in ['control','dinov3']
        self.kind=kind;self.features=OrderedDict();self.hits=0;self.misses=0
        self.actual_encoded_images=0;self.encoding_seconds=0.;self.reference_exact_images=0
        self.check_reference=check_reference;self.feature_disk_writes=0
        if kind=='control':
            base=ROOT/'alignment/v6'
            assets=json.loads((base/'evidence/theia_assets.json').read_text())
            config=AutoConfig.from_pretrained(str(base/'assets/theia_backbone'),local_files_only=True)
            self.model=AutoModel.from_config(config);self.model.pooler=torch.nn.Identity()
            self.processor=AutoImageProcessor.from_pretrained(str(base/'assets/theia_backbone'),local_files_only=True)
            with safe_open(base/'assets/theia/model.safetensors',framework='pt',device='cpu') as f:
                prefix='backbone.model.';state={k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
            self.model.load_state_dict(state,strict=True)
            self.identity=dict(kind='theia',model='theaiinstitute/theia-base-patch16-224-cdiv',revision=assets[0]['revision'],grid='native14',output='encoder_patch768_no_CLS',
                assets=assets,preprocess='pinned_AutoImageProcessor',processor=self.processor.to_dict())
        else:
            self.processor=None
            self.model,info=DINOv3ViTModel.from_pretrained(str(ROOT/'alignment/assets/facebook/dinov3-vitb16-pretrain-lvd1689m'),local_files_only=True,output_loading_info=True,torch_dtype=torch.float32)
            assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys')
            assert self.model.config.num_register_tokens==4 and self.model.config.patch_size==16 and self.model.config.hidden_size==768
            self.identity=dict(kind='dinov3_patch',model='facebook/dinov3-vitb16-pretrain-lvd1689m',revision='5931719e67bbdb9737e363e781fb0c67687896bc',
                grid='native14',output='patch768_exclude_CLS4registers',preprocess='fullframe_cv2area224_ImageNet_no_crop',precision='FP32weights_BF16autocast_then_CPU_BF16rounding')
        self.identity['dataset_split']=json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256']
        self.model.eval().requires_grad_(False).cuda()
        assert not any(p.requires_grad for p in self.model.parameters())
        assert all(p.dtype==torch.float32 for p in self.model.parameters() if p.is_floating_point())
        self.reference_root=ROOT/'alignment/v6/cache/theia'/identity_hash(self.identity)[:16] if kind=='control' else None
        if check_reference:
            assert kind=='control' and json.loads((self.reference_root/'identity.json').read_text())==self.identity

    @torch.no_grad()
    def encode(self,rgb):
        started=time.perf_counter()
        if self.kind=='control':x=self.processor(images=[rgb],return_tensors='pt')['pixel_values'].cuda()
        else:
            value=cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA)
            x=torch.from_numpy(value.copy())[None].permute(0,3,1,2).cuda().float()/255
            x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.autocast('cuda',dtype=torch.bfloat16):output=self.model(pixel_values=x).last_hidden_state
        first=1 if self.kind=='control' else 5
        assert output.shape==(1,196+first,768)
        # Exact same single-image and CPU-rounding path as the old Theia cache.
        value=output[:,first:].float().reshape(1,14,14,768).contiguous()[0].detach().cpu().to(torch.bfloat16)
        assert value.shape==(14,14,768) and torch.isfinite(value).all()
        torch.cuda.synchronize();self.encoding_seconds+=time.perf_counter()-started;self.actual_encoded_images+=1
        return value

    @torch.no_grad()
    def targets(self,window,data):
        assert window['split']==data.split and data.split in ['train','validation']
        assert window['episode_index'] in {e['episode_index'] for e in data.episodes}
        _,frames=data.episode(window['episode_index']);values=[]
        for offset in [0,2]:
            for view,camera in enumerate(['image','wrist_image']):
                frame=min(window['current_index']+offset,len(frames[camera])-1);rgb=frames[camera][frame]
                rgb_hash=hashlib.sha256(rgb.tobytes()).hexdigest();key=(data.split,rgb_hash)
                if key in self.features:self.hits+=1;feature=self.features[key]
                else:
                    self.misses+=1;feature=self.encode(rgb);self.features[key]=feature
                    if self.check_reference:
                        path=self.reference_root/f"{window['split']}_e{window['episode_index']}_f{frame}_v{view}.pt"
                        reference=torch.load(path,map_location='cpu',weights_only=False)
                        assert reference['rgb_sha256']==rgb_hash and reference['teacher_identity']==identity_hash(self.identity)
                        assert torch.equal(feature,reference['feature']);self.reference_exact_images+=1
                self.features.move_to_end(key)
                while len(self.features)>64:self.features.popitem(last=False)
                values.append(feature)
        return arrange_patches(torch.stack(values).reshape(2,2,14,14,768)).cuda().float()

    def cost(self):
        return dict(actual_encoded_images=self.actual_encoded_images,encoding_seconds=self.encoding_seconds,
            RAM_cache_entries=len(self.features),RAM_cache_max_entries=64,hits=self.hits,misses=self.misses,
            feature_disk_writes=0,reference_BF16_exact_images=self.reference_exact_images,
            no_OOD_data_paths=True,teacher_used_only_for_loss=True)
