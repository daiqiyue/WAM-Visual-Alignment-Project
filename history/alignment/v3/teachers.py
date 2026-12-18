"""Frozen real-frame supervision, separate per-frame cache shards by split/config."""
from .common import *
import numpy as np
import torch
from torch.nn import functional as F
from transformers import DINOv3ViTModel,Dinov2WithRegistersModel

class RealTeacher:
 def __init__(self,kind):
  self.kind=kind
  cls,relative,revision=(DINOv3ViTModel,'facebook/dinov3-vitb16-pretrain-lvd1689m','5931719e67bbdb9737e363e781fb0c67687896bc') if kind=='cls' else (Dinov2WithRegistersModel,'facebook/dinov2-with-registers-base','a1d738ccfa7ae170945f210395d99dde8adb1805')
  kwargs={'torch_dtype':torch.bfloat16} if kind=='cls' else {}
  self.model,info=cls.from_pretrained(str(ROOT/'alignment/assets'/relative),local_files_only=True,output_loading_info=True,**kwargs)
  assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys')
  self.model.eval().requires_grad_(False).cuda()
  self.identity={'revision':revision,'kind':kind,'input_hw':224 if kind=='cls' else 448,'grid':None if kind=='cls' else '32_to14_per_camera_bilinear','normalization':'ImageNet','data':json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256']}
  self.root=BASE/'cache'/('dino3_cls' if kind=='cls' else 'dino2_patch')/digest(self.identity)[:16];self.root.mkdir(parents=True,exist_ok=True)
  write(self.root/'identity.json',self.identity)
  self.hits=0;self.misses=0
 @torch.no_grad()
 def targets(self,window,data,offsets=None):
  _,frames=data.episode(window['episode_index']);items=[];missing=[]
  offsets=offsets if offsets is not None else ([2,4,6,8] if self.kind=='cls' else [0,2]);n=len(frames['image'])
  for offset in offsets:
   for v,cam in enumerate(['image','wrist_image']):
    frame=min(window['current_index']+offset,n-1)
    import cv2
    rgb=frames[cam][frame]
    if self.kind=='cls':rgb=cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA)
    rgb_hash=hashlib.sha256(rgb.tobytes()).hexdigest();key=f"{window['split']}_e{window['episode_index']}_f{frame}_v{v}"
    path=self.root/(key+'.pt');items.append((path,rgb_hash))
    if path.exists():self.hits+=1
    else:missing.append((path,rgb_hash,rgb));self.misses+=1
  if missing:
   x=torch.from_numpy(np.stack([row[2] for row in missing]).copy()).permute(0,3,1,2).cuda().float()/255
   if self.kind=='patch':x=F.interpolate(x,(448,448),mode='bilinear',align_corners=False)
   x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
   with torch.autocast('cuda',dtype=torch.bfloat16):output=self.model(pixel_values=x).last_hidden_state
   if self.kind=='cls':features=output[:,0]
   else:
    patches=output[:,1+self.model.config.num_register_tokens:];assert patches.shape[1]==1024
    features=F.interpolate(patches.float().reshape(-1,32,32,768).permute(0,3,1,2),(14,14),mode='bilinear',align_corners=False).permute(0,2,3,1)
   for (path,rgb_hash,_),feature in zip(missing,features):
    temp=path.with_suffix(f'.partial.{os.getpid()}');torch.save({'identity':self.identity,'rgb_sha256':rgb_hash,'feature':feature.detach().to(device='cpu',dtype=torch.bfloat16)},temp);temp.replace(path)
  values=[]
  for path,rgb_hash in items:
   payload=torch.load(path,map_location='cpu',weights_only=False)
   assert payload['identity']==self.identity and payload['rgb_sha256']==rgb_hash
   values.append(payload['feature'])
  value=torch.stack(values).cuda().float()
  if self.kind=='cls':return value[None]
  views=value.reshape(2,2,14,14,768)
  return torch.cat([views[:,0],views[:,1]],dim=2).reshape(1,784,768)
