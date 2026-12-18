from .common import *
import numpy as np
import torch
from torch.nn import functional as F
from wrappers.models import CurrentObservation

def load_runtime(mode,out,seed=0):
 verify_v3();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
 if mode.startswith('svam_'):
  from v3.svam_factory import setup
 else:
  from v3.methods import setup
 from v3.methods import freeze_identity
 runtime=setup(mode,out,seed,inference=True);gate=json.loads((ROOT/'formal_training_complete_v3.json').read_text());row=next(r for r in gate['models'] if r['mode']==mode and r['training_seed']==seed);path=ROOT/row['checkpoint'];assert sha(path)==row['sha256']
 payload=torch.load(path,map_location='cpu',weights_only=False);assert payload['identity']==freeze_identity(runtime)
 own=dict(runtime.model.named_parameters());expected={n for n,p in own.items() if p.requires_grad or n.startswith('svam_decouplers.')};assert set(payload['parameters'])==expected
 with torch.no_grad():
  for n,value in payload['parameters'].items():own[n].copy_(value.to(own[n].device))
 runtime.model.eval().requires_grad_(False);write(Path(out)/'diagnostic_checkpoint.json',row);return runtime,row

def data_items(split):
 from v3.data import ExpandedWindows
 data=ExpandedWindows(split);plan=json.loads((BASE/'plan.json').read_text());return data,[s for s in plan['probe_windows'] if s['split']==split]

def action(runtime,features,current,seed):
 state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
 with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
  torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1);head=runtime.model.action_model
  raw=head.predict_action(features.to(head.dtype),torch.from_numpy(state).cuda().to(head.dtype))[0,:,:7].float().cpu().numpy()
 normalized=np.clip(raw,-1,1);normalized[:,6]=np.where(normalized[:,6]<.5,0,1)
 lo=np.array(runtime.adapter.stats['min']);hi=np.array(runtime.adapter.stats['max']);mask=runtime.adapter.stats.get('mask',np.ones_like(lo,dtype=bool))
 physical=np.where(mask,.5*(normalized+1)*(hi-lo)+lo,normalized);executed=physical.copy();executed[:,6]=np.where(physical[:,6]<.5,1,-1)
 return {'raw_normalized':raw,'normalized':normalized,'physical':physical,'executed':executed}

def differences(a,b):
 d=a['executed']-b['executed'];dn=a['raw_normalized']-b['raw_normalized']
 return {'normalized_translation_RMS':float(np.sqrt(np.mean(dn[:,:3]**2))),'normalized_rotation_RMS':float(np.sqrt(np.mean(dn[:,3:6]**2))),'physical_translation_RMS':float(np.sqrt(np.mean(d[:,:3]**2))),'physical_rotation_RMS':float(np.sqrt(np.mean(d[:,3:6]**2))),'gripper_disagreements_out_of8':int(np.count_nonzero(d[:,6])),'physical_translation_max_abs':float(np.abs(d[:,:3]).max()),'physical_rotation_max_abs':float(np.abs(d[:,3:6]).max())}

def groups(tensor):
 x=tensor.float().reshape(1,2,14,28,-1)
 return {f'{time}_{view}':x[:,ti,:,14*vi:14*(vi+1),:] for ti,time in enumerate(['current','future']) for vi,view in enumerate(['external','wrist'])}

def feature_difference(a,b):
 values={}
 for name,x in groups(a).items():
  y=groups(b)[name];xc=x-x.mean((1,2),keepdim=True);yc=y-y.mean((1,2),keepdim=True)
  values[name]={'cosine':float(F.cosine_similarity(x,y,dim=-1).mean()),'centered_spatial_cosine':float(F.cosine_similarity(xc,yc,dim=-1).mean()),'relative_L2':float((x-y).norm()/x.norm().clamp_min(1e-8)),'reference_RMS':float(x.square().mean().sqrt())}
 return values

class DiagnosticTeacher:
 def __init__(self,kind):
  self.kind=kind
  from transformers import Dinov2WithRegistersModel,DINOv3ViTModel
  path=ROOT/'alignment/assets'/('facebook/dinov2-with-registers-base' if kind=='patch' else 'facebook/dinov3-vitb16-pretrain-lvd1689m')
  cls=Dinov2WithRegistersModel if kind=='patch' else DINOv3ViTModel;extra={} if kind=='patch' else {'torch_dtype':torch.bfloat16}
  self.model,info=cls.from_pretrained(str(path),local_files_only=True,output_loading_info=True,**extra);assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys');self.model.eval().requires_grad_(False).cuda()
  self.identity={'kind':kind,'source':str(path.relative_to(ROOT)),'revision':'a1d738ccfa7ae170945f210395d99dde8adb1805' if kind=='patch' else '5931719e67bbdb9737e363e781fb0c67687896bc','preprocess':'v3 ImageNet; patch direct rawRGB bilinear448/32to14; CLS cv2area224','cache_is_v4_only':True};self.root=BASE/'cache'/kind;self.root.mkdir(parents=True,exist_ok=True)
 @torch.no_grad()
 def extract(self,rgb):
  import cv2
  images=[np.ascontiguousarray(cv2.resize(x,(224,224),interpolation=cv2.INTER_AREA) if self.kind=='cls' else x) for x in rgb];paths=[self.root/(digest([self.identity,hashlib.sha256(x.tobytes()).hexdigest()])+'.pt') for x in images];missing=[i for i,p in enumerate(paths) if not p.exists()]
  for start in range(0,len(missing),8):
   batch=missing[start:start+8];x=torch.from_numpy(np.stack([images[i] for i in batch])).permute(0,3,1,2).cuda().float()/255
   if self.kind=='patch':x=F.interpolate(x,(448,448),mode='bilinear',align_corners=False)
   x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
   with torch.autocast('cuda',dtype=torch.bfloat16):value=self.model(pixel_values=x).last_hidden_state
   if self.kind=='cls':value=value[:,0]
   else:value=F.interpolate(value[:,1+self.model.config.num_register_tokens:].float().reshape(-1,32,32,768).permute(0,3,1,2),(14,14),mode='bilinear',align_corners=False).permute(0,2,3,1)
   for i,feature in zip(batch,value):torch.save(feature.detach().cpu().to(torch.bfloat16),paths[i])
  return torch.stack([torch.load(p,map_location='cpu',weights_only=True) for p in paths]).cuda().float()
 def targets(self,item,data,offsets):
  _,frames=data.episode(item['episode_index']);rgbs=[frames[cam][min(item['current_index']+o,len(frames[cam])-1)] for o in offsets for cam in ['image','wrist_image']];values=self.extract(rgbs)
  if self.kind=='cls':return values[None]
  value=values.reshape(len(offsets),2,14,14,768);return torch.cat([value[:,0],value[:,1]],dim=2).reshape(1,len(offsets)*392,768)

def current_from_pair(pair,which):
 rgb=pair[which+'_rgb'][0];return CurrentObservation(rgb[0].copy(),rgb[1].copy(),pair['proprio'][0].astype(np.float32).copy(),str(pair['instruction']))

