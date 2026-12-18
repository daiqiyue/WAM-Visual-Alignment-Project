"""Native normalized pixels and float32 timesteps, with future noise slots retained."""
from .common import ROOT
import torch
from src.runtime import CosmosRuntime
from wrappers.models import CurrentObservation

class V3Runtime(CosmosRuntime):
 @torch.no_grad()
 def prepare_current(self,current,seed,steps=1):
  assert isinstance(current,CurrentObservation)
  inputs=self.model.backbone_interface.build_cosmos_inputs(images=[[self.adapter.image(current)]],instructions=[current.instruction])
  video=self.e._coerce_videos_to_bcthw(inputs['videos'],height=224,width=448).to(device='cuda',dtype=self.e.vae.dtype)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   prompt=self.prompt(current.instruction)
   generator=torch.Generator(device='cuda').manual_seed(seed)
   z,cond,mask,indicator=self.e.prepare_latents(video=video,batch_size=1,num_channels_latents=int(self.e.transformer.config.in_channels)-1,height=224,width=448,num_frames_in=1,num_frames_out=5,dtype=torch.float32,device=torch.device('cuda'),generator=generator)
  scheduler=type(self.e.scheduler).from_config(self.e.scheduler.config);scheduler.set_timesteps(steps,device='cuda')
  return {'z':z,'cond':cond,'mask':mask.to(self.e.transformer.dtype),'indicator':indicator,'prompt':prompt,'scheduler':scheduler,'seed':seed}
 def forward_video(self,prepared,z,sigma,layers=(17,)):
  captures={};handles=[]
  for layer in layers:
   def hook(module,args,out,index=layer):captures[index]=out[0] if isinstance(out,(tuple,list)) else out
   handles.append(self.e.transformer.transformer_blocks[layer].register_forward_hook(hook))
  mask=prepared['mask'];indicator=prepared['indicator'];dtype=self.e.transformer.dtype
  cond_timestep=torch.ones_like(indicator)*float(self.adapter.config.framework.cosmos25.conditional_frame_timestep)
  # Native keeps this arithmetic/result float32; early bf16 conversion shifts time embeddings.
  timestep=indicator*cond_timestep+(1-indicator)*sigma
  try:
   with torch.autocast('cuda',dtype=torch.bfloat16):
    flow=self.e.transformer(hidden_states=(mask*prepared['cond']+(1-mask)*z).to(dtype),condition_mask=mask,timestep=timestep,encoder_hidden_states=prepared['prompt'],padding_mask=z.new_zeros(1,1,224,448,dtype=dtype),return_dict=False)[0]
  finally:
   for h in handles:h.remove()
  return flow,captures
 def video_training_pass(self,current,real_future_rgb,seed):
  import numpy as np
  from torch.nn import functional as F
  p=self.prepare_current(current,seed,1)
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   # Float32 native pixel normalization BEFORE converting the entire clip to bf16.
   rgb=np.concatenate([self.adapter.image(current)[None],np.asarray(real_future_rgb)],axis=0)
   clip=torch.from_numpy(rgb.copy()).permute(3,0,1,2)[None].float()/255
   clip=((clip-.5)/.5).to(device='cuda',dtype=self.e.vae.dtype)
   raw=self.e.vae.encode(clip).latent_dist.mean.float()
   mean=self.e.latents_mean.to(device=raw.device,dtype=raw.dtype);std=self.e.latents_std.to(device=raw.device,dtype=raw.dtype)
   if mean.ndim==5:mean=mean[:,:,:raw.shape[2]]
   if std.ndim==5:std=std[:,:,:raw.shape[2]]
   target=((raw-mean)/std)[:,:,1:]
   generator=torch.Generator(device='cuda').manual_seed(seed+4000)
   t=torch.rand((1,1,1,1,1),generator=generator,device='cuda',dtype=torch.float32)
   noise=torch.randn(target.shape,generator=generator,device='cuda')
   z=p['z'].clone();z[:,:,1:]=(1-t)*target+t*noise
  flow,_=self.forward_video(p,z,t,())
  return F.mse_loss(flow[:,:,1:].float(),noise-target)
