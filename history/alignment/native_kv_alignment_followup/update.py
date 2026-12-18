"""Original native action/video update plus same-forward current K/V supervision."""

from collections import OrderedDict
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from v6.checkpoint import rng
from v34.verify_training import same_values
from v508_paired_visual_training_path.losses import action_and_alignment


@contextmanager
def action_seed(index):
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(500000+index)
        if devices:
            torch.cuda.manual_seed_all(500000+index)
        yield


class CurrentTeacher:
    """The validated original GPU encoder, encoding current causal clips only."""
    def __init__(self):
        from v67_arps.teacher import Teacher
        before = rng()
        self.original = Teacher()
        assert same_values(before, rng())
        assert not any(p.requires_grad for p in self.original.model.parameters())
        self.cache = OrderedDict()
        self.clips, self.hits, self.seconds = 0, 0, 0.

    @torch.no_grad()
    def current(self, item, data):
        from v66_arps.teacher_fields import pool_video_tokens
        key = (data.split, item['episode_index'], item['current_index'])
        before = rng()
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key].cuda()
        table, frames = data.episode(item['episode_index'])
        step = item['current_index']
        indices = self.original.timeline.causal_clip(step, len(table))
        assert len(indices) == 4 and max(indices) == step and min(indices) >= 0
        assert np.array_equal(item['current'].image, frames['image'][step])
        assert np.array_equal(item['current'].wrist_image, frames['wrist_image'][step])
        pixels = self.original.processor(videos=[frames[c][list(indices)] for c in ('image','wrist_image')],
                                         return_tensors='pt')['pixel_values_videos'].float().cuda()
        assert pixels.shape == (2,4,3,256,256)
        torch.cuda.synchronize()
        started = perf_counter()
        features = self.original.encode(pixels)
        torch.cuda.synchronize()
        self.seconds += perf_counter()-started
        self.clips += 2
        field = pool_video_tokens(features,4,16,8).reshape(1,2,64,1024)
        target = ((field-self.original.mean.cuda())/self.original.std.cuda()).detach()
        assert torch.isfinite(target).all() and not target.requires_grad
        assert same_values(before,rng()), 'Teacher changed policy RNG'
        self.cache[key] = target.cpu()
        while len(self.cache) > 64:
            self.cache.popitem(last=False)
        return target

    def cost(self):
        return dict(actual_encoded_clips=self.clips, encoding_seconds=self.seconds,
                    cache_hits=self.hits, maximum_cpu_cache_entries=64,
                    target_frame_scope='original clean current/past only',
                    no_online_teacher=True, feature_disk_writes=0)


def update(runtime, opt, data, row, weight, teacher=None, diagnostic=False):
    index = row['index']
    item = data.at(row['window'])
    assert item['split'] == 'train' and item['key'] == row['reference']['key']
    assert (teacher is None) == (weight == 0)
    runtime.train_mode()
    opt.zero_grad(set_to_none=True)
    target = teacher.current(item,data) if teacher is not None else None
    features, mapping = runtime.action_conditioning_pass(item['current'],100000+index)
    assert not mapping['GT_future_in_condition'] and mapping['camera_order'] == ['external','wrist']
    memories = runtime.memories(features,item['current'])
    with action_seed(index):
        action, auxiliary = action_and_alignment(runtime, memories, item, target)
    assert torch.isfinite(action) and (auxiliary is None or torch.isfinite(auxiliary))
    evidence = None
    if diagnostic and auxiliary is not None:
        video_params = [v for v in runtime.e.transformer.parameters() if v.requires_grad]
        bridge_params = [v for v in runtime.model.action_model.bridge.parameters() if v.requires_grad]
        derivative = torch.autograd.grad(auxiliary, video_params+bridge_params, allow_unused=True, retain_graph=True)
        def norm(values):
            return sum(float(v.float().square().sum()) for v in values if v is not None)**.5
        evidence = dict(video_lora_gradient=norm(derivative[:len(video_params)]),
                        bridge_gradient=norm(derivative[len(video_params):]), teacher_input_in_policy=False)
        assert evidence['video_lora_gradient'] > 0 and evidence['bridge_gradient'] > 0
        del derivative
    loss = action if auxiliary is None else action+weight*auxiliary
    loss.backward()
    action_value = float(action.detach())
    auxiliary_value = float(auxiliary.detach()) if auxiliary is not None else None
    del loss, action, auxiliary, target, features, memories
    video_value = None
    if bool(item['future_valid'].all()):
        video = runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
        assert torch.isfinite(video)
        video.backward()
        video_value = float(video.detach())
        del video
    norm = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(norm)
    opt.step()
    return dict(step=index+1,key=item['key'],action=action_value,video=video_value,
                auxiliary=auxiliary_value,gradient_norm=float(norm),weight=weight,gradient=evidence)
