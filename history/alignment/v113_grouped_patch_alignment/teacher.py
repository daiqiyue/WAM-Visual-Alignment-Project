"""Read clean episode RGB using the pinned DINOv2 patch convention."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import Dinov2WithRegistersModel

from .model import GRID, GROUPS, group_patch_targets

ASSET = (Path(__file__).resolve().parents[1] / 'assets/facebook/dinov2-with-registers-base')
OFFSETS = tuple(offset for group in GROUPS for offset in group)
CAMERAS = ('image', 'wrist_image')


class FrozenPatchTeacher:
    def __init__(self, device):
        self.device = torch.device(device)
        self.model, info = Dinov2WithRegistersModel.from_pretrained(
            str(ASSET), local_files_only=True, output_loading_info=True)
        assert not any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys'))
        self.model = self.model.to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def targets(self, window, data):
        assert window['split'] == data.split and data.split in ('train', 'validation')
        _, frames = data.episode(window['episode_index'])
        start = window['current_index']
        size = len(frames['image'])
        assert 0 <= start < size and size == len(frames['wrist_image'])
        future_valid = torch.tensor([[start + offset < size for offset in OFFSETS[1:]]],
                                    device=self.device, dtype=torch.bool)
        rgb = np.stack([frames[view][min(size - 1, start + offset)] for offset in OFFSETS for view in CAMERAS])
        images = torch.from_numpy(rgb).to(self.device).permute(0, 3, 1, 2).float() / 255
        images = F.interpolate(images, (448, 448), mode='bilinear', align_corners=False)
        mean = images.new_tensor([.485, .456, .406])[None, :, None, None]
        std = images.new_tensor([.229, .224, .225])[None, :, None, None]
        images = (images - mean) / std
        with torch.autocast('cuda', torch.bfloat16, enabled=self.device.type == 'cuda'):
            hidden = torch.cat([self.model(pixel_values=chunk).last_hidden_state for chunk in images.split(2)])
        patches = hidden[:, 1 + self.model.config.num_register_tokens:].float()
        assert patches.shape[1:] == (1024, 768)
        patches = patches.reshape(-1, 32, 32, 768).permute(0, 3, 1, 2)
        resized = F.interpolate(patches, (GRID, GRID), mode='bilinear', align_corners=False)
        resized = resized.permute(0, 2, 3, 1).reshape(1, 5, 2, GRID, GRID, 768)
        return group_patch_targets(resized, future_valid)
