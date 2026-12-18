"""Frozen current-image CSA target, bounded RAM only, isolated from native policy RNG/precision."""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import CLIPVisionConfig, CLIPVisionModel, CLIPImageProcessor
from v33.common import ROOT, SHARED
from v62.attention import final_block

ASSETS = SHARED / 'assets/cosmos_visual_alignment/v61_instruction_teacher'


def precision_flags():
    return (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)


@contextmanager
def teacher_precision():
    before = precision_flags()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast('cuda', enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


class FrozenCSATeacher:
    def __init__(self):
        self.configuration = json.loads((ROOT / 'alignment/v61/diagnostic_plan.json').read_text())
        config = json.loads((ASSETS / 'clip/config.json').read_text())
        with torch.random.fork_rng(devices=[]):
            self.model = CLIPVisionModel(CLIPVisionConfig.from_dict(config['vision_config']))
        with safe_open(ASSETS / 'clip/model.safetensors', framework='pt', device='cpu') as weights:
            state = {k: weights.get_tensor(k) for k in weights.keys() if k.startswith('vision_model.')}
            constant = state.pop('vision_model.embeddings.position_ids')
            assert torch.equal(constant, self.model.vision_model.embeddings.position_ids)
            assert set(state) == set(self.model.state_dict())
            self.model.load_state_dict(state, strict=True)
            self.projection = weights.get_tensor('visual_projection.weight').float().cuda()
        del state
        self.model.eval().requires_grad_(False).float().cuda()
        self.processor = CLIPImageProcessor.from_pretrained(str(ASSETS / 'clip'), local_files_only=True)
        with np.load(ROOT / 'alignment/v61/results/maps.npz', allow_pickle=False) as arrays:
            self.text = torch.from_numpy(arrays['text_embeddings'].copy()).float().cuda()
        assert self.text.shape == (10, 768)
        self.cache = OrderedDict()
        self.hits = self.misses = 0
        self.forward_seconds = 0.

    @torch.no_grad()
    def map_rgb(self, rgb, task):
        assert rgb.shape == (256, 256, 3) and rgb.dtype == np.uint8 and task in range(10)
        rgb_hash = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        key = (rgb_hash, task)
        flags = precision_flags()
        if key in self.cache:
            probability, metadata = self.cache[key]
            self.cache.move_to_end(key); self.hits += 1
            return probability.cuda(), dict(metadata, cache_hit=True)
        self.misses += 1
        pixels = self.processor(images=rgb, return_tensors='pt')['pixel_values'].cuda().float()
        assert pixels.shape == (1, 3, 224, 224)
        torch.cuda.synchronize(); started = time.perf_counter()
        with teacher_precision():
            encoded = self.model(pixel_values=pixels, output_hidden_states=True)
            features, weights = final_block(self.model.vision_model.encoder.layers[-1], encoded.hidden_states[-2], True)
            assert float((weights.sum(-1)-2).abs().max()) <= 1e-5
            patches = self.model.vision_model.post_layernorm(features[:, 1:])
            scores = F.normalize(F.linear(patches, self.projection), dim=-1) @ self.text.T
            all_scores = F.interpolate(scores[0].T.reshape(1, 10, 16, 16), (14, 14), mode='area').reshape(10,196)
            distributions = torch.softmax(all_scores / self.configuration['spatial_temperature'], dim=-1)
            probability = distributions[task]
            class_mean = torch.softmax(all_scores.mean(0) / self.configuration['spatial_temperature'], dim=-1)
            metadata = dict(rgb_sha256=rgb_hash, task_index=task, current_RGB_only=True,
                grid=[14,14], text=self.configuration['instructions'][task],
                TV_from_uniform=float((probability-1/196).abs().sum()/2),
                TV_from_next_task=float((probability-distributions[(task+1)%10]).abs().sum()/2),
                TV_from_alltask_mean=float((probability-class_mean).abs().sum()/2),
                temperature=self.configuration['spatial_temperature'], precision='GPUFP32/TF32disabled inside teacher only')
            saved = probability.detach().cpu()
        assert precision_flags() == flags
        self.forward_seconds += time.perf_counter()-started
        assert torch.isfinite(saved).all() and abs(float(saved.sum())-1) < 1e-5
        self.cache[key] = (saved, metadata)
        while len(self.cache) > 64:
            self.cache.popitem(last=False)
        return saved.cuda(), dict(metadata, cache_hit=False)

    def target(self, item, data):
        episode = next(e for e in data.episodes if e['episode_index'] == item['episode_index'])
        task = item['task_index']
        assert episode['instruction'] == self.configuration['instructions'][task]
        _, frames = data.episode(item['episode_index'])
        rgb = frames['image'][item['current_index']]
        target, metadata = self.map_rgb(rgb, task)
        return target, dict(metadata, sample=item['key'], RGB_offset=0, camera='external')

    def cost(self):
        return dict(actual_image_encoder_calls=self.misses, hits=self.hits, RAM_cache_entries=len(self.cache),
            RAM_cache_limit=64, forward_and_map_seconds=self.forward_seconds, original_feature_cache_writes=0,
            only_current_clean_RGB=True, teacher_used_only_for_loss=True, all_parameters_frozen=all(not p.requires_grad for p in self.model.parameters()))
