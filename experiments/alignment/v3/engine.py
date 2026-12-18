from .common import *
from .methods import supervised
import time
import numpy as np
import torch


def optimizer_for(runtime):
 params=[p for p in runtime.model.parameters() if p.requires_grad]
 return torch.optim.AdamW(params,lr=1e-5,betas=(.9,.95),weight_decay=1e-8)

def gradients(runtime,losses):
 named=[(n,p) for n,p in runtime.e.transformer.named_parameters() if 'lora_' in n and p.requires_grad]
 values={}
 for name,loss in losses.items():
  if loss is None or not loss.requires_grad or not named:values[name]=None;continue
  g=torch.autograd.grad(loss,[p for _,p in named],retain_graph=True,allow_unused=True)
  values[name]=[torch.zeros_like(p).flatten() if v is None else v.detach().float().flatten() for (_,p),v in zip(named,g)]
 out={'scope':'only runtime.e.transformer lora parameters, action LoRA excluded','parameter_names':[n for n,_ in named]}
 for name,v in values.items():out[name+'_gradient_norm']=None if v is None else float(torch.cat(v).norm())
 if values.get('action') is not None and values.get('weighted_alignment') is not None:
  a=torch.cat(values['action']);b=torch.cat(values['weighted_alignment']);out['action_alignment_cosine']=float(torch.nn.functional.cosine_similarity(a,b,dim=0))
 return out

def update(runtime,data,item,index,optimizer,weight=.1,gradient_diagnostic=False):
 start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 noise_index=runtime.seed*1000000+index
 target=runtime.teacher.targets(item,data) if runtime.mode in ['agra_cosmos','robustwam_cosmos'] else None
 runtime.model.action_model.train();runtime.e.transformer.train(runtime.video_trainable)
 if hasattr(runtime.model,'svam_fusion'):runtime.model.svam_fusion.train()
 optimizer.zero_grad(set_to_none=True)
 f,mapping=runtime.action_conditioning_pass(item['current'],100000+noise_index,layers=(8,17) if runtime.mode=='agra_cosmos' else (17,))
 condition=runtime.policy_features(f[17],item['current'])
 torch.manual_seed(500000+noise_index);torch.cuda.manual_seed_all(500000+noise_index)
 action=runtime.action_loss(condition,item)
 alignment=supervised(runtime,f,item,target) if target is not None else action.new_zeros(())
 total=action+weight*alignment;assert torch.isfinite(total)
 diagnostics=gradients(runtime,{'action':action,'weighted_alignment':weight*alignment}) if gradient_diagnostic else None
 total.backward()
 del condition,f
 video_value=None
 video_valid=bool(item['future_valid'].all())
 if runtime.video_trainable and video_valid:
  video=runtime.video_training_pass(item['current'],item['future_rgb'],110000+noise_index);assert torch.isfinite(video)
  if gradient_diagnostic:
   video_grad=gradients(runtime,{'video':video});diagnostics.update(video_grad)
  video.backward();video_value=float(video.detach())
 parameters=[p for p in runtime.model.parameters() if p.requires_grad]
 norm=torch.nn.utils.clip_grad_norm_(parameters,1);assert torch.isfinite(norm)
 changed_names=[]
 if gradient_diagnostic:
  before={n:p.detach().clone() for n,p in runtime.model.named_parameters() if p.requires_grad}
 optimizer.step();torch.cuda.synchronize()
 if gradient_diagnostic:
  changed_names=[n for n,p in runtime.model.named_parameters() if p.requires_grad and not torch.equal(p,before[n])]
  diagnostics['actual_optimizer_changed_parameters']=changed_names
  assert not runtime.video_trainable or any('lora_' in n and 'action_model' not in n for n in changed_names)
 return {'step':index+1,'sample':item['key'],'episode_index':item['episode_index'],'task_index':item['task_index'],'action_loss':float(action.detach()),'alignment_loss':float(alignment.detach()),'video_loss':video_value,'alignment_weight':weight,'grad_norm':float(norm),'video_tail_valid':video_valid,'future_valid':item['future_valid'].tolist(),'seconds':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'diagnostics':diagnostics}

@torch.no_grad()
def validate(runtime,data,count=None):
 runtime.model.eval();rows=[];count=count or len(data.episodes)*2
 for i in range(count):
  item=data.get(i);f,_=runtime.action_conditioning_pass(item['current'],900+i,layers=(8,17) if runtime.mode=='agra_cosmos' else (17,))
  condition=runtime.policy_features(f[17],item['current'])
  with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
   torch.manual_seed(900+i);torch.cuda.manual_seed_all(900+i);loss=runtime.action_loss(condition,item)
  row={'sample':item['key'],'action_loss':float(loss),'task_index':item['task_index']}
  if runtime.mode in ['agra_cosmos','robustwam_cosmos']:
   target=runtime.teacher.targets(item,data);row['alignment_loss']=float(supervised(runtime,f,item,target))
   if runtime.mode=='agra_cosmos':
    cosine=torch.nn.functional.cosine_similarity(runtime.model.agra_projector(f[8]),target,dim=-1)
    row['alignment_current_cosine']=float(cosine[:,:392].mean())
    row['alignment_future_cosine']=float(cosine[:,392:].mean()) if item['future_valid'][0] else None
   else:
    current_cls=runtime.teacher.targets(item,data,offsets=[0]).repeat(1,4,1)
    row['repeat_current_teacher_future_cosine']=float(torch.nn.functional.cosine_similarity(current_cls,target,dim=-1).mean())
    predicted=runtime.model.robust_alignment_head(runtime.model.robust_queries.latest.float())
    row['query_future_cosine']=float(torch.nn.functional.cosine_similarity(predicted,target.expand_as(predicted),dim=-1).mean())
  rows.append(row)
 return {'mean_action_loss':sum(r['action_loss'] for r in rows)/len(rows),'samples':rows,'windows':len(rows),'unique_episodes':len({r['sample'].split(':')[0] for r in rows}),'scope':'independent old episode-level validation; no final OOD'}
