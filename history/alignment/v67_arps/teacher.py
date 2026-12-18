"""Frozen pretrained video encoder; real frames are loss targets only, bounded RAM cache."""
from collections import OrderedDict
from contextlib import contextmanager
import json,time
import numpy as np
import torch
from transformers import VJEPA2Model,VJEPA2VideoProcessor
from v6.checkpoint import rng
from v34.verify_training import same_values
from v66_arps.temporal import TargetTimeline
from v66_arps.teacher_fields import pool_video_tokens
from .common import BASE,ASSETS

@contextmanager
def precision():
    old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    try:
        with torch.autocast('cuda',enabled=False):yield
    finally:torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=old

class Teacher:
    def __init__(self,standardized=True):
        assert json.loads((BASE/'teacher_assets_completed.json').read_text())['status']=='completed'
        self.timeline=TargetTimeline();self.cache=OrderedDict();self.calls=self.hits=self.misses=0;self.seconds=0.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.model,info=VJEPA2Model.from_pretrained(ASSETS/'teacher',local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
            self.processor=VJEPA2VideoProcessor.from_pretrained(ASSETS/'teacher',local_files_only=True)
        for key in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']:assert not info.get(key),info
        self.model.eval().requires_grad_(False);self.model.encoder.cuda()
        self.stats=json.loads((ASSETS/'teacher_stats.json').read_text()) if standardized else None
        if self.stats:
            assert self.stats['fitted_split']=='train'
            self.mean=torch.tensor(self.stats['mean']);self.std=torch.tensor(self.stats['std'])
        self.load_info=info;self.last_pixels=None

    @torch.no_grad()
    def encode(self,pixels):
        with precision():return self.model.get_vision_features(pixels)

    def raw(self,item,data):
        key=(data.split,item['episode_index'],item['current_index'])
        if key in self.cache:
            self.hits+=1;self.cache.move_to_end(key);return self.cache[key]
        self.misses+=1;before=rng()
        table,frames=data.episode(item['episode_index']);t=item['current_index']
        assert np.array_equal(item['current'].image,frames['image'][t])
        assert np.array_equal(item['current'].wrist_image,frames['wrist_image'][t])
        schedule=self.timeline.targets(t,len(table));endpoints=[t]
        for group in schedule['horizons']:endpoints.extend(group['endpoints'])
        assert len(set(endpoints))==len(endpoints)
        clips=[]
        for end in endpoints:
            indices=self.timeline.causal_clip(end,len(table))
            for cam in ['image','wrist_image']:clips.append(frames[cam][list(indices)])
        prepared=self.processor(videos=clips,return_tensors='pt')['pixel_values_videos']
        assert tuple(prepared.shape)==(len(clips),4,3,256,256),prepared.shape
        pixels=prepared.float().cuda();self.last_pixels=pixels[:2].detach().cpu() if self.last_pixels is None else self.last_pixels
        torch.cuda.synchronize();started=time.perf_counter()
        with torch.no_grad():features=self.encode(pixels)
        assert features.shape==(len(clips),512,1024),features.shape
        field=pool_video_tokens(features,4,16,8).reshape(len(endpoints),2,64,1024).cpu()
        torch.cuda.synchronize();self.seconds+=time.perf_counter()-started;self.calls+=len(clips)
        fields={end:field[i][None] for i,end in enumerate(endpoints)}
        current=fields[t];future=[];valid=[]
        for group in schedule['horizons']:
            valid.append(group['valid'])
            future.append(torch.stack([fields[u] for u in group['endpoints']]).mean(0) if group['valid'] else torch.full_like(current,float('nan')))
        value=(current,torch.stack(future,1),torch.tensor(valid,dtype=torch.bool)[None],
            dict(episode=item['episode_index'],frame=t,endpoints=endpoints,current_clip=list(schedule['current_clip']),future_groups=schedule['horizons'],camera_order=['external','wrist'],teacher_target_in_actor_input=False))
        assert same_values(before,rng()),'Frozen teacher changed policy RNG'
        self.cache[key]=value
        while len(self.cache)>64:self.cache.popitem(last=False)
        return value

    def targets(self,item,data):
        current,future,valid,meta=self.raw(item,data)
        assert self.stats is not None
        current=(current-self.mean)/self.std;future=(future-self.mean)/self.std
        return current.cuda(),future.cuda(),valid.cuda(),meta

    def cost(self):
        return dict(actual_encoded_clips=self.calls,encoding_seconds=self.seconds,cache_hits=self.hits,cache_misses=self.misses,
            cache_entries=len(self.cache),cache_max_entries=64,feature_disk_writes=0,all_parameters_frozen=not any(p.requires_grad for p in self.model.parameters()),
            preprocessing='official deterministic resize292/center_crop256/normalization; exactlyfour suppliedframes; no sampling/augmentation',
            loss_only=True,real_future_in_policy_input=False)
