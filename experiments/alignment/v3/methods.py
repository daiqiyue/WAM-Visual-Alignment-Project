from .common import *
from .runtime import V3Runtime
from .teachers import RealTeacher
from collections import OrderedDict
import torch
from torch.nn import functional as F
from src.svam import Decouplers,QueryFusion
from src.robustwam import install_queries
from src.agra import PatchProjector
from src.teachers import SVAMTeachers

MODES=['continued_baseline','frozen_video_baseline','svam_cosmos','svam_structure_control','robustwam_cosmos','agra_cosmos','robustwam_query_control']

def setup(mode,out,seed=0,decoupler=None,inference=False):
 interface=json.loads((BASE/'common_interface_v3.json').read_text())
 assert hashlib.sha256((BASE/'runtime.py').read_bytes()).hexdigest()==interface['runtime_source_sha256'],'Frozen v3 runtime changed'
 alias='robustwam_cosmos' if mode=='robustwam_query_control' else mode
 runtime=V3Runtime(out,alias,action_update='lora',seed=seed);runtime.mode=mode;runtime.reference_cache=OrderedDict();runtime.teacher=None
 if mode.startswith('svam_'):
  with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
   torch.manual_seed(100+seed);torch.cuda.manual_seed_all(100+seed)
   runtime.model.svam_decouplers=Decouplers().cuda();runtime.model.svam_fusion=QueryFusion().cuda()
  if decoupler:
   state=torch.load(decoupler,map_location='cpu',weights_only=False)
   assert state['C0']==runtime.c0['identity_sha256'] and state['v3_interface']=='native_float32_pixels_timestep_v1'
   runtime.model.svam_decouplers.load_state_dict(state['decouplers'],strict=True)
  runtime.model.svam_decouplers.eval().requires_grad_(False)
  runtime.teacher=SVAMTeachers(out/'current_teachers')
  def references(current):
   rgb=runtime.adapter.image(current)[None];key=hashlib.sha256(rgb.tobytes()).hexdigest()
   if key not in runtime.reference_cache:runtime.reference_cache[key]=runtime.teacher.extract(rgb)
   runtime.reference_cache.move_to_end(key)
   while len(runtime.reference_cache)>64:runtime.reference_cache.popitem(last=False)
   return {k:v[None].cuda().float() for k,v in runtime.reference_cache[key].items()}
  def adapt(features,current):
   with torch.no_grad():pred=runtime.model.svam_decouplers(features,references(current))
   return runtime.model.svam_fusion(features,pred)
  runtime.svam_reference_features=references;runtime.adapt_policy_features=adapt
 elif mode.startswith('robustwam_'):
  install_queries(runtime)
  if mode=='robustwam_cosmos' and not inference:runtime.teacher=RealTeacher('cls')
 elif mode=='agra_cosmos':
  with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
   torch.manual_seed(400+seed);torch.cuda.manual_seed_all(400+seed);runtime.model.agra_projector=PatchProjector().cuda()
  if not inference:runtime.teacher=RealTeacher('patch')
 runtime.model.eval()
 write(out/'method_parameter_audit.json',{'mode':mode,'C0':runtime.c0['identity_sha256'],'inference_setup':inference,
   'trainable_parameters':sum(p.numel() for p in runtime.model.parameters() if p.requires_grad),
   'trainable_names':[n for n,p in runtime.model.named_parameters() if p.requires_grad],
   'action_original_base_frozen':True,'video_trainable':runtime.video_trainable,
   'teacher':getattr(runtime.teacher,'identity',getattr(runtime.teacher,'audit',None)),
   'current_teachers_online':mode.startswith('svam_')})
 return runtime

def supervised(runtime,features,item,target):
 if runtime.mode=='agra_cosmos':
  pred=runtime.model.agra_projector(features[8]);assert pred.shape==target.shape==(1,784,768)
  # Current token group always valid; first future RGB must exist for group1.
  mask=pred.new_tensor([1.,float(item['future_valid'][0])]).repeat_interleave(392)[None]
  return ((1-F.cosine_similarity(pred,target,dim=-1))*mask).sum()/mask.sum()
 if runtime.mode=='robustwam_cosmos':
  q=runtime.model.robust_queries.latest;pred=runtime.model.robust_alignment_head(q.float())
  mask=torch.from_numpy(item['future_valid'].repeat(2)).to(device='cuda',dtype=torch.float32)[None].expand(pred.shape[0],-1)
  return ((1-F.cosine_similarity(pred,target.expand(pred.shape[0],-1,-1),dim=-1))*mask).sum()/mask.sum().clamp_min(1)
 return features[17].new_zeros(())

def freeze_identity(runtime):
 return {'C0':runtime.c0['identity_sha256'],'v3_interface':'native_float32_pixels_timestep_v1','interface_identity':json.loads((BASE/'common_interface_v3.json').read_text())['identity_sha256'],'mode':runtime.mode,'seed':runtime.seed,'data':json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256']}
