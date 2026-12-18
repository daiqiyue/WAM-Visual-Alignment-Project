"""Frozen patch teachers. Real future frames are a loss-only interface."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoImageProcessor, Dinov2WithRegistersModel
from safetensors import safe_open

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]

def identity_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def arrange_patches(values):
    """Input [T,view,row,col,C]; Cosmos flattens [T,row,view*col,C]."""
    assert values.shape[:4] == (2, 2, 14, 14)
    return torch.cat([values[:, 0], values[:, 1]], dim=2).reshape(1, 784, values.shape[-1])

class PatchTeacher:
    def __init__(self, kind):
        assert kind in ['dinov2', 'theia']
        self.kind = kind
        self.processor = None
        if kind == 'dinov2':
            asset = ROOT/'alignment/assets/facebook/dinov2-with-registers-base'
            self.model, info = Dinov2WithRegistersModel.from_pretrained(
                str(asset), local_files_only=True, output_loading_info=True)
            assert not info['missing_keys'] and not info['unexpected_keys']
            self.identity = dict(kind=kind, revision='a1d738ccfa7ae170945f210395d99dde8adb1805',
                                 preprocess='v3_float_bilinear448_imagenet', grid='32_to14', output='patch768')
        else:
            assets = json.loads((BASE/'evidence/theia_assets.json').read_text())
            config = AutoConfig.from_pretrained(str(BASE/'assets/theia_backbone'), local_files_only=True)
            self.model = AutoModel.from_config(config)
            # Official Theia removes the unused pretrained DeiT pooler.
            self.model.pooler = torch.nn.Identity()
            self.processor = AutoImageProcessor.from_pretrained(str(BASE/'assets/theia_backbone'), local_files_only=True)
            # Load only the pretrained encoder. No remote code execution or
            # incidental download of the original DeiT weights/translators.
            with safe_open(BASE/'assets/theia/model.safetensors', framework='pt', device='cpu') as weights:
                prefix = 'backbone.model.'
                state = {name[len(prefix):]: weights.get_tensor(name)
                         for name in weights.keys() if name.startswith(prefix)}
            assert state, 'Check official Theia encoder prefix before running'
            self.model.load_state_dict(state, strict=True)
            self.identity = dict(kind=kind, model='theaiinstitute/theia-base-patch16-224-cdiv',
                                 revision=assets[0]['revision'], grid='native14', output='encoder_patch768_no_CLS',
                                 assets=assets, preprocess='pinned_AutoImageProcessor',
                                 processor=self.processor.to_dict())
        self.model.eval().requires_grad_(False).cuda()
        self.identity['dataset_split'] = json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256']
        self.cache = BASE/'cache'/kind/identity_hash(self.identity)[:16]
        self.cache.mkdir(parents=True, exist_ok=True)
        (self.cache/'identity.json').write_text(json.dumps(self.identity, indent=2)+'\n')

    @torch.no_grad()
    def encode(self, rgbs):
        if self.kind == 'theia':
            x = self.processor(images=list(rgbs), return_tensors='pt')['pixel_values'].cuda()
        else:
            x = torch.from_numpy(np.stack(rgbs).copy()).permute(0,3,1,2).cuda().float()/255
            x = F.interpolate(x, (448,448), mode='bilinear', align_corners=False)
            x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = self.model(pixel_values=x).last_hidden_state
        extra = getattr(self.model.config, 'num_register_tokens', 0)
        patches = output[:, 1+extra:]
        size = 14 if self.kind == 'theia' else 32
        assert patches.shape[1:] == (size*size,768), patches.shape
        patches = patches.float().reshape(-1,size,size,768).permute(0,3,1,2)
        if size != 14:
            patches = F.interpolate(patches, (14,14), mode='bilinear', align_corners=False)
        return patches.permute(0,2,3,1).contiguous()

    @torch.no_grad()
    def targets(self, window, data):
        _, frames = data.episode(window['episode_index'])
        values = []
        for offset in [0,2]:
            for view, camera in enumerate(['image','wrist_image']):
                frame = min(window['current_index']+offset, len(frames[camera])-1)
                rgb = frames[camera][frame]
                rgb_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
                path = self.cache/f"{window['split']}_e{window['episode_index']}_f{frame}_v{view}.pt"
                if path.exists():
                    payload = torch.load(path, map_location='cpu', weights_only=False)
                    assert payload['rgb_sha256'] == rgb_hash
                    assert payload['teacher_identity'] == identity_hash(self.identity)
                else:
                    feature = self.encode([rgb])[0].cpu().to(torch.bfloat16)
                    payload = dict(feature=feature, rgb_sha256=rgb_hash, teacher_identity=identity_hash(self.identity))
                    temp = path.with_suffix(f'.partial.{os.getpid()}')
                    torch.save(payload,temp); temp.replace(path)
                values.append(payload['feature'])
        return arrange_patches(torch.stack(values).reshape(2,2,14,14,768)).cuda().float()
