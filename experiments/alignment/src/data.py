"""Explicit current observation, training-only future and action fields."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'phase1'))
from wrappers.models import CurrentObservation


class LiberoWindows:
    def __init__(self,split='train'):
        self.manifest=json.loads((ROOT/'alignment/data_manifest.json').read_text())
        self.episodes=[e for e in self.manifest['optimization_subset'] if e['split']==split]
        self.episodes.sort(key=lambda e:(e['task_index'],e['episode_index']))
        self.root=ROOT/'phase1/assets'/self.manifest['repo_id']
        stats_path=ROOT/'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero/dataset_statistics.json'
        self.stats=json.loads(stats_path.read_text())['franka']['action']

    # The bounded subset has 20 training episodes. Keeping their uint8 clips
    # avoids re-decoding both complete MP4s at every round-robin update; measured
    # job CPU peaks leave room under the 96GB allocation. No RGB values change.
    @lru_cache(maxsize=20)
    def episode(self,index):
        table=pd.read_parquet(self.root/f'data/chunk-000/episode_{index:06d}.parquet')
        frames={}
        for cam in ['image','wrist_image']:
            path=self.root/f'videos/chunk-000/observation.images.{cam}/episode_{index:06d}.mp4'
            with av.open(str(path)) as container:
                frames[cam]=np.stack([f.to_ndarray(format='rgb24') for f in container.decode(video=0)])
            assert len(frames[cam])==len(table),'Video/table indexing mismatch'
        return table,frames

    def get(self,index):
        # Round-robin over task-major episode ordering to cover all tasks in 10 updates.
        order=sorted(self.episodes,key=lambda e:(sum(x['task_index']==e['task_index'] and x['episode_index']<e['episode_index'] for x in self.episodes),e['task_index']))
        ep=order[index%len(order)]
        table,frames=self.episode(ep['episode_index'])
        times=(10,42,74)
        t=times[(index//len(order))%len(times)]
        assert t+8<len(table),'Fixed window exceeds trajectory endpoint'
        current=CurrentObservation(frames['image'][t].copy(),frames['wrist_image'][t].copy(),np.asarray(table.iloc[t]['observation.state'],dtype=np.float32).copy(),ep['instruction'])
        future=[]
        for offset in [2,4,6,8]:
            future.append(np.concatenate([cv2.resize(frames[c][t+offset],(224,224),interpolation=cv2.INTER_AREA) for c in ['image','wrist_image']],axis=1))
        actions=np.stack([np.asarray(table.iloc[t+i]['action'],dtype=np.float32) for i in range(8)])
        lo,hi=np.asarray(self.stats['min']),np.asarray(self.stats['max'])
        norm=2*(actions-lo)/np.maximum(hi-lo,1e-6)-1
        # Native normalization mask keeps binary gripper semantics in [0,1].
        norm=np.where(np.asarray(self.stats.get('mask',np.ones(len(lo),dtype=bool))),norm,actions)
        action_dim=8
        padded=np.zeros((8,action_dim),dtype=np.float32);padded[:,:actions.shape[-1]]=norm
        mask=np.zeros_like(padded);mask[:,:actions.shape[-1]]=1
        state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,-1)
        assert state.shape[-1]==16
        return {'current':current,'future_rgb':np.stack(future),'actions':padded,'action_mask':mask,'state':state,'key':f"episode{ep['episode_index']}:frame{t}",'episode_index':ep['episode_index'],'current_index':t,'task_index':ep['task_index'],'split':ep['split']}
