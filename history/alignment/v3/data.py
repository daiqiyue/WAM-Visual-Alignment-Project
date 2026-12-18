"""All old training episodes, balanced tasks and deterministic varying windows."""
from .common import ROOT,BASE,digest
from functools import lru_cache
import json
import av,cv2
import numpy as np
import pandas as pd
from wrappers.models import CurrentObservation

class ExpandedWindows:
 def __init__(self,split='train'):
  self.manifest=json.loads((ROOT/'dataset_split_v3.json').read_text());self.split=split
  self.episodes=sorted([e for e in self.manifest['episodes'] if e['split']==split and e['length']>=9],key=lambda e:(e['task_index'],e['episode_index']))
  self.groups={t:sorted([e for e in self.episodes if e['task_index']==t],key=lambda e:digest(['v3_episode_order',e['episode_index']])) for t in range(10)}
  self.root=ROOT/'phase1/assets'/self.manifest['repo_id']
  self.stats=json.loads((ROOT/'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero/dataset_statistics.json').read_text())['franka']['action']
  self.coverage=set();self.episodes_used=set()
 @lru_cache(maxsize=20)
 def episode(self,index):
  table=pd.read_parquet(self.root/f'data/chunk-000/episode_{index:06d}.parquet');frames={}
  for cam in ['image','wrist_image']:
   with av.open(str(self.root/f'videos/chunk-000/observation.images.{cam}/episode_{index:06d}.mp4')) as container:
    frames[cam]=np.stack([f.to_ndarray(format='rgb24') for f in container.decode(video=0)])
   assert len(frames[cam])==len(table)
  return table,frames
 def spec(self,index):
  if self.split=='train':
   task=index%10;visit=index//10;group=self.groups[task]
   ep=group[(visit//4)%len(group)]
   # Cycle trajectory thirds, choose deterministically within each stage, include tails.
   stage=visit%3;lo=int(ep['length']*stage/3);hi=max(lo+1,int(ep['length']*(stage+1)/3))
   frame=lo+int(digest(['v3_window',index,ep['episode_index']])[:16],16)%(hi-lo)
  else:
   ep=self.episodes[(index//2)%len(self.episodes)];frame=int((ep['length']-1)*[.25,.75][index%2])
  return {'episode_index':ep['episode_index'],'frame':frame,'task_index':ep['task_index'],'split':self.split}
 def get(self,index):return self.at(self.spec(index))
 def at(self,spec):
  ep=next(e for e in self.episodes if e['episode_index']==spec['episode_index']);t=spec['frame'];assert 0<=t<ep['length'] and spec.get('split',self.split)==self.split
  table,frames=self.episode(ep['episode_index']);assert len(table)==ep['length'];n=len(table)
  current=CurrentObservation(frames['image'][t].copy(),frames['wrist_image'][t].copy(),np.asarray(table.iloc[t]['observation.state'],dtype=np.float32).copy(),ep['instruction'])
  future=[];future_valid=[]
  for offset in [2,4,6,8]:
   i=min(t+offset,n-1);future_valid.append(t+offset<n)
   future.append(np.concatenate([cv2.resize(frames[c][i],(224,224),interpolation=cv2.INTER_AREA) for c in ['image','wrist_image']],axis=1))
  actions=np.stack([np.asarray(table.iloc[min(t+i,n-1)]['action'],dtype=np.float32) for i in range(8)])
  lo,hi=np.asarray(self.stats['min']),np.asarray(self.stats['max']);norm=2*(actions-lo)/np.maximum(hi-lo,1e-6)-1
  norm=np.where(np.asarray(self.stats.get('mask',np.ones(len(lo),dtype=bool))),norm,actions)
  padded=np.zeros((8,8),np.float32);padded[:,:7]=norm
  mask=np.zeros_like(padded);mask[:,:7]=(t+np.arange(8)<n)[:,None]
  state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,-1)
  key=f"episode{ep['episode_index']}:frame{t}";self.coverage.add(key);self.episodes_used.add(ep['episode_index'])
  return {'current':current,'future_rgb':np.stack(future),'future_valid':np.array(future_valid,dtype=bool),'actions':padded,'action_mask':mask,'state':state,'key':key,'episode_index':ep['episode_index'],'current_index':t,'task_index':ep['task_index'],'split':self.split}
 def coverage_report(self):
  return {'split':self.split,'unique_episodes':len(self.episodes_used),'unique_windows':len(self.coverage),'episodes':sorted(self.episodes_used),'windows':sorted(self.coverage),'per_task':{str(t):{'episodes':sum(e['episode_index'] in self.episodes_used for e in self.groups[t]),'windows':sum(int(k.split(':')[0][7:]) in {e['episode_index'] for e in self.groups[t]} for k in self.coverage)} for t in range(10)}}
