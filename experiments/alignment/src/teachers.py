"""Frozen official S-VAM teachers; targets retain time, camera and patch axes."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'alignment/env_overlay'))
sys.path.insert(0, str(ROOT / 'alignment/vendor/S-VAM/Depth-Anything-3/src'))


def normalize_views(rgb):
    """T,H,2W,3 uint8 -> V,T,3,H,W; never resize across the camera seam."""
    assert rgb.dtype == np.uint8 and rgb.ndim == 4 and rgb.shape[1:3] == (224, 448)
    views = np.stack([rgb[:, :, :224], rgb[:, :, 224:]], axis=0)
    x = torch.from_numpy(views.copy()).permute(0, 1, 4, 2, 3).cuda().float() / 255
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, None, :, None, None]
    return (x - mean) / std


class SVAMTeachers:
    def __init__(self, out):
        from transformers import Dinov2WithRegistersModel
        from depth_anything_3.model.dinov2.dinov2 import DinoV2
        from accelerate import init_empty_weights
        start = time.perf_counter()
        self.semantic = Dinov2WithRegistersModel.from_pretrained(
            str(ROOT / 'alignment/assets/facebook/dinov2-with-registers-base'),
            local_files_only=True).eval().requires_grad_(False).cuda()
        source = ROOT / 'alignment/assets/depth-anything/DA3NESTED-GIANT-LARGE'
        config = json.loads((source / 'config.json').read_text())['config']['anyview']['net']
        kwargs = {k: v for k, v in config.items() if k != '__object__'}
        # The official constructor calls item() on a small CPU linspace. Move
        # parameters to meta without changing tensor factories/buffer devices.
        with init_empty_weights(include_buffers=False):
            self.geometry = DinoV2(**kwargs)
        prefix = 'model.da3.backbone.'
        with safe_open(source / 'model.safetensors', framework='pt', device='cpu') as f:
            weights = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        result = self.geometry.load_state_dict(weights, strict=True, assign=True)
        self.geometry.eval().requires_grad_(False).to(device='cuda', dtype=torch.bfloat16)
        self.audit = {'semantic': 'DINOv2 ViT-B/14 with four registers, normalized patch tokens',
                      'geometry': 'DA3 nested anyview ViT-G/14, stage 0 (block 19), 3072D',
                      'geometry_config': kwargs, 'geometry_loaded_keys': len(weights),
                      'missing': list(result.missing_keys), 'unexpected': list(result.unexpected_keys),
                      'camera_processing': 'two independent sequences, each with its own temporal frames',
                      'teacher_patch_grid': [16, 16], 'rgb_per_camera': [224, 224],
                      'normalization': 'ImageNet, matching official S-VAM teacher extraction',
                      'geometry_ref_view_strategy': 'official default saddle_balanced',
                      'inference_autocast': 'bf16', 'load_seconds': time.perf_counter()-start}
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / 'teacher_load_audit.json').write_text(json.dumps(self.audit, indent=2)+'\n')

    @torch.no_grad()
    def extract(self, rgb):
        x = normalize_views(rgb)
        v, t, c, h, w = x.shape
        with torch.autocast('cuda', dtype=torch.bfloat16):
            # HF returns final LayerNorm features; remove CLS and all four registers.
            out = self.semantic(pixel_values=x.reshape(v*t, c, h, w)).last_hidden_state
            sem = out[:, 1+self.semantic.config.num_register_tokens:]
            stages, _ = self.geometry(x)
            geo = stages[0][0]
        sem = sem.reshape(v, t, 256, 768).permute(1, 0, 2, 3).contiguous()
        geo = geo.permute(1, 0, 2, 3).contiguous()
        assert geo.shape == (t, v, 256, 3072)
        assert torch.isfinite(sem).all() and torch.isfinite(geo).all()
        assert all(p.grad is None and not p.requires_grad for m in (self.semantic, self.geometry) for p in m.parameters())
        return {'semantic': sem.to(dtype=torch.bfloat16, device='cpu'),
                'geometry': geo.to(dtype=torch.bfloat16, device='cpu')}
