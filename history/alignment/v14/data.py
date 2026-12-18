"""Fixed, audited native paired RGB with unchanged C0 action targets/masks."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from wrappers.models import CurrentObservation
from v3.common import digest

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'alignment/v14'


class Windows:
    def __init__(self,split='train'):
        assert split in ['train','validation'];self.split=split
        self.plan=json.loads((BASE/'paired_data/plan.json').read_text())
        audit=json.loads((BASE/'paired_data/render_audit.json').read_text())
        assert audit['status']=='completed_training_image_cache_audit' and audit['admitted_to_training_smoke']
        assert audit['cached_episodes']==318 and audit['unique_windows']==2007
        self.cache={r['episode_index']:r for r in audit['rows']}
        self.windows={w['key']:w for w in self.plan['windows'] if w['split']==split}
        self.sequence=self.plan['sequence'][split]
        manifest=json.loads((ROOT/'dataset_split_v3.json').read_text())
        self.episodes=sorted([e for e in manifest['episodes'] if e['split']==split and e['length']>=9],key=lambda e:(e['task_index'],e['episode_index']))
        self.groups={t:sorted([e for e in self.episodes if e['task_index']==t],key=lambda e:digest(['v3_episode_order',e['episode_index']])) for t in range(10)}
        labels=json.loads((BASE/'paired_data/label_verification.json').read_text())
        with np.load(labels['arrays_path']) as values:
            self.labels={str(key):dict(actions=values['actions'][i].copy(),action_mask=values['action_mask'][i].copy(),future_valid=values['future_valid'][i].copy()) for i,key in enumerate(values['keys'])}
        self.coverage=set();self.episodes_used=set()

    def spec(self,index):
        if self.split=='train':
            # The exact next-update restoration probe reuses an existing window.
            assert 0<=index<=len(self.sequence)
            key=self.sequence[0 if index==len(self.sequence) else index];w=self.windows[key]
            return dict(episode_index=w['episode_index'],frame=w['frame'],task_index=w['task_index'],split=self.split)
        assert 0<=index<2*len(self.episodes)
        episode=self.episodes[index//2];frame=int((episode['length']-1)*[.25,.75][index%2])
        return dict(episode_index=episode['episode_index'],frame=frame,task_index=episode['task_index'],split=self.split)

    @lru_cache(maxsize=384)
    def episode(self,episode_index):
        row=self.cache[episode_index]
        assert hashlib.sha256(Path(row['RGB_path']).read_bytes()).hexdigest()==row['RGB_sha256']
        with np.load(row['RGB_path']) as values:return {name:values[name].copy() for name in values.files}

    def get(self,index):return self.at(self.spec(index))

    def at(self,spec):
        assert spec.get('split',self.split)==self.split
        key=f'episode{spec["episode_index"]}:frame{spec["frame"]}';w=self.windows[key]
        assert spec['task_index']==w['task_index']
        arrays=self.episode(w['episode_index']);frame=w['frame']
        clean_pos=np.flatnonzero(arrays['frames']==frame);current_pos=np.flatnonzero(arrays['current_frames']==frame)
        assert len(clean_pos)==len(current_pos)==1
        clean_RGB=arrays['clean_RGB'][int(clean_pos[0])];background_RGB=arrays['background_current_RGB'][int(current_pos[0])]
        proprio=arrays['current_proprio'][int(current_pos[0])].astype(np.float32).copy()
        current=CurrentObservation(clean_RGB[0].copy(),clean_RGB[1].copy(),proprio,w['instruction'])
        background=replace(current,image=background_RGB[0].copy(),wrist_image=background_RGB[1].copy())
        future=[]
        for future_frame in w['RGB_converted_frame_indices'][1:]:
            position=np.flatnonzero(arrays['frames']==future_frame);assert len(position)==1
            RGB=arrays['clean_RGB'][int(position[0])]
            future.append(np.concatenate([cv2.resize(RGB[c],(224,224),interpolation=cv2.INTER_AREA) for c in [0,1]],axis=1))
        target=self.labels[key]
        state=np.stack([np.sin(proprio),np.cos(proprio)],axis=-1).reshape(1,-1)
        self.coverage.add(key);self.episodes_used.add(w['episode_index'])
        return dict(current=current,background_current=background,future_rgb=np.stack(future),
                    future_valid=target['future_valid'].copy(),actions=target['actions'].copy(),action_mask=target['action_mask'].copy(),
                    state=state,key=key,episode_index=w['episode_index'],current_index=frame,task_index=w['task_index'],split=self.split,
                    data_domain='actual_native_pre_action_render',RGB_frame_indices=list(w['RGB_converted_frame_indices']))

    def coverage_report(self):
        return dict(split=self.split,unique_episodes=len(self.episodes_used),unique_windows=len(self.coverage),
                    episodes=sorted(self.episodes_used),windows=sorted(self.coverage),
                    per_task={str(t):dict(episodes=sum(e['episode_index'] in self.episodes_used for e in self.groups[t]),
                        windows=sum(int(k.split(':')[0][7:]) in {e['episode_index'] for e in self.groups[t]} for k in self.coverage)) for t in range(10)},
                    original_episode_split=[308,71],RGB_source='new actual native renders; not old LeRobot RGB',
                    full_validation_episode_count=71,evaluated_fixed_validation_episode_subset=10 if self.split=='validation' else None)
