"""Three separate Cosmos paths; GT future can only enter video loss or teachers."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'phase1'))
from wrappers.models import DiT4DiT,CurrentObservation,assert_compute_node


class LoRALinear(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__();self.base=base
        self.base.requires_grad_(False)
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=np.sqrt(5))
        self.scale=1.0

    @property
    def weight(self):return self.base.weight

    @property
    def bias(self):return self.base.bias

    def forward(self,x):
        base=self.base(x)
        with torch.autocast('cuda',enabled=False):
            delta=F.linear(F.linear(x.float(),self.lora_A),self.lora_B)
        return base+delta.to(base.dtype)*self.scale


def install_lora(module,rank=8):
    names=[]
    for name,child in list(module.named_modules()):
        if isinstance(child,nn.Linear) and name.rsplit('.',1)[-1] in ['to_q','to_v']:
            parent=module.get_submodule(name.rsplit('.',1)[0])
            setattr(parent,name.rsplit('.',1)[-1],LoRALinear(child,rank))
            names.append(name)
    assert names,'No attention projections matched LoRA specification'
    return names


class CosmosRuntime:
    def __init__(self,out,mode='frozen_video_baseline',rank=8,action_update='full',seed=0):
        assert_compute_node();self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.adapter=DiT4DiT(self.out)
        self.model=self.adapter.model;self.e=self.model.backbone_interface.extractor
        self.mode=mode;self.seed=seed;self.c0=json.loads((ROOT/'alignment/configs/C0.json').read_text())
        self.prompt_cache={}
        if self.e._hook_handle is not None:
            self.e._hook_handle.remove();self.e._hook_handle=None
        self.e._cached_hidden.clear()
        self.model.requires_grad_(False)
        self.action_update=action_update
        self.action_lora_names=[]
        # V1 full-head updates are retained as failed optimization diagnostics.
        # V2 keeps the published bf16 action DiT and updates attention LoRA only.
        if action_update=='full':
            self.model.action_model.float().requires_grad_(True)
        else:
            assert action_update=='lora'
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(200+seed);torch.cuda.manual_seed(200+seed)
                self.action_lora_names=install_lora(self.model.action_model,rank)
        self.lora_names=[]
        self.video_trainable=mode in ['continued_baseline','agra_cosmos','robustwam_cosmos']
        if self.video_trainable:
            self.lora_names=install_lora(self.e.transformer,rank)
            self.e.transformer.enable_gradient_checkpointing()
        self.model.eval()
        self.parameter_audit()

    def parameter_audit(self):
        parameters=[{'name':n,'shape':list(p.shape),'dtype':str(p.dtype),'numel':p.numel()} for n,p in self.model.named_parameters() if p.requires_grad]
        allowed={id(p) for p in self.model.action_model.parameters()}
        for name,p in self.model.named_parameters():
            if p.requires_grad and id(p) not in allowed:assert 'lora_A' in name or 'lora_B' in name
        result={'C0':self.c0['identity_sha256'],'mode':self.mode,'action_update':self.action_update,'action_lora_modules':self.action_lora_names,'trainable_parameters':sum(x['numel'] for x in parameters),'parameters':parameters,'lora_modules':self.lora_names,'normalization':'released franka min/max and mask; no new statistics','action_shape':{'padded_dim':self.adapter.config.framework.action_model.action_dim,'horizon':self.adapter.config.framework.action_model.action_horizon,'state_dim':self.adapter.config.framework.action_model.state_dim}}
        (self.out/'parameter_audit.json').write_text(json.dumps(result,indent=2)+'\n')
        return result

    @torch.no_grad()
    def prompt(self,instruction):
        if instruction not in self.prompt_cache:
            self.e.text_encoder.cuda().eval()
            result,_=self.e.encode_prompt([instruction],device=self.e.device,dtype=self.e.transformer.dtype,guidance_scale=1.0,max_sequence_length=self.e.max_sequence_length)
            self.prompt_cache[instruction]=result.detach().cpu()
            self.e.text_encoder.cpu();torch.cuda.empty_cache()
        return self.prompt_cache[instruction].cuda()

    @torch.no_grad()
    def prepare_current(self,current,seed,steps=1):
        assert isinstance(current,CurrentObservation),'Only explicit current observation is allowed'
        image=self.adapter.image(current)
        # Already normalized B,C,T,H,W; only a single actual RGB time enters the VAE.
        video=torch.from_numpy(image.copy()).permute(2,0,1)[None,:,None].cuda().to(self.e.vae.dtype)/127.5-1
        prompt=self.prompt(current.instruction)
        generator=torch.Generator(device='cuda').manual_seed(seed)
        z,cond,mask,indicator=self.e.prepare_latents(video=video,batch_size=1,num_channels_latents=int(self.e.transformer.config.in_channels)-1,height=224,width=448,num_frames_in=1,num_frames_out=5,dtype=torch.float32,device=torch.device('cuda'),generator=generator)
        scheduler=type(self.e.scheduler).from_config(self.e.scheduler.config)
        scheduler.set_timesteps(steps,device='cuda')
        dtype=self.e.transformer.dtype
        return {'z':z,'cond':cond,'mask':mask.to(dtype),'indicator':indicator,'prompt':prompt,'scheduler':scheduler,'seed':seed}

    def forward_video(self,prepared,z,sigma,layers=(17,)):
        captures={};handles=[]
        for layer in layers:
            def hook(module,args,out,index=layer):
                captures[index]=out[0] if isinstance(out,(tuple,list)) else out
            handles.append(self.e.transformer.transformer_blocks[layer].register_forward_hook(hook))
        dtype=self.e.transformer.dtype
        mask=prepared['mask'];indicator=prepared['indicator']
        cond_t=float(self.adapter.config.framework.cosmos25.conditional_frame_timestep)
        timestep=indicator*cond_t+(1-indicator)*sigma
        inputs=mask*prepared['cond']+(1-mask)*z
        try:
            flow=self.e.transformer(hidden_states=inputs.to(dtype),condition_mask=mask,timestep=timestep.to(dtype),encoder_hidden_states=prepared['prompt'],padding_mask=z.new_zeros(1,1,224,448,dtype=dtype),return_dict=False)[0]
        finally:
            for handle in handles:handle.remove()
        return flow,captures

    def action_conditioning_pass(self,current,seed,layers=(17,)):
        prepared=self.prepare_current(current,seed,1)
        sigma=prepared['scheduler'].sigmas[0].to(device='cuda',dtype=self.e.transformer.dtype).reshape(1)
        ctx=torch.enable_grad() if self.video_trainable and self.e.transformer.training else torch.no_grad()
        with ctx:
            _,features=self.forward_video(prepared,prepared['z'],sigma,layers)
        return features,{'seed':seed,'sigma':float(sigma.item()),'latent_shape':list(prepared['z'].shape),'layers_zero_based':list(layers),'camera_order':['external','wrist'],'rgb_indices':[0,2,4,6,8],'latent_rgb_groups':[[0],[2,4,6,8]],'grid_hw':[14,28],'views_split_token_column':14,'condition_input_fields':['current_rgb','instruction'],'GT_future_in_condition':False}

    @torch.no_grad()
    def sample_future_video(self,current,seed,steps=20):
        self.e.transformer.eval()
        p=self.prepare_current(current,seed,steps);z=p['z'];first=None
        init_hash=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest()
        flow_velocity=(z-p['cond']).to(self.e.transformer.dtype)*p['mask']
        for i,t in enumerate(p['scheduler'].timesteps):
            sigma=p['scheduler'].sigmas[i].to(device='cuda',dtype=self.e.transformer.dtype).reshape(1)
            flow,features=self.forward_video(p,z,sigma,(17,) if i==0 else ())
            if i==0:first=features[17].detach()
            if str(p['scheduler'].config.prediction_type)=='flow_prediction':flow=flow_velocity+flow*(1-p['mask'])
            z=p['scheduler'].step(flow,t,z,return_dict=False)[0]
        video=self.e._decode_latents_to_video(z)
        meta={'seed':seed,'steps':steps,'initial_noise_sha256':init_hash,'student_and_video_same_trajectory':True,'C0':self.c0['identity_sha256'],'sigma_first':float(p['scheduler'].sigmas[0]),'rgb_indices':[0,2,4,6,8],'condition_frame_count':1}
        return first,video,meta

    def video_training_pass(self,current,real_future_rgb,seed):
        p=self.prepare_current(current,seed,1)
        with torch.no_grad():
            future=torch.from_numpy(np.array(real_future_rgb,copy=True)).permute(3,0,1,2)[None].cuda().to(self.e.vae.dtype)/127.5-1
            current_x=torch.from_numpy(self.adapter.image(current).copy()).permute(2,0,1)[None,:,None].cuda().to(self.e.vae.dtype)/127.5-1
            # Full clip is encoded ONLY as a video-loss target; its first latent is discarded.
            raw=self.e.vae.encode(torch.cat([current_x,future],dim=2)).latent_dist.mean.float()
            mean=self.e.latents_mean.to(device=raw.device,dtype=raw.dtype)
            std=self.e.latents_std.to(device=raw.device,dtype=raw.dtype)
            if mean.ndim==5:mean=mean[:,:,:raw.shape[2]]
            if std.ndim==5:std=std[:,:,:raw.shape[2]]
            full=(raw-mean)/std
            target=full[:,:,1:]
            generator=torch.Generator(device='cuda').manual_seed(seed+4000)
            t=torch.rand((1,1,1,1,1),generator=generator,device='cuda',dtype=torch.float32)
            noise=torch.randn(target.shape,generator=generator,device='cuda')
            z=p['z'].clone();z[:,:,1:]=(1-t)*target+t*noise
        flow,_=self.forward_video(p,z,t,())
        return F.mse_loss(flow[:,:,1:].float(),noise-target)

    def action_loss(self,features,window):
        head=self.model.action_model
        dtype=head.dtype
        actions=torch.from_numpy(window['actions'])[None].cuda().to(dtype)
        state=torch.from_numpy(window['state'])[None].cuda().to(dtype)
        mask=torch.from_numpy(window['action_mask'])[None].cuda().float()
        repeats=int(self.adapter.config.trainer.repeated_diffusion_steps)
        return head(features.to(dtype).repeat(repeats,1,1),actions.repeat(repeats,1,1),mask.repeat(repeats,1,1),state.repeat(repeats,1,1))

    def policy_features(self,features,current):
        # Method adapters operate on the actual policy path. Teacher supervision
        # never enters this interface; S-VAM may use current-only references.
        if hasattr(self,'adapt_policy_features'):
            return self.adapt_policy_features(features,current)
        return features

    @torch.no_grad()
    def audit_action_lora_identity(self,current,seed=81):
        assert self.action_update=='lora'
        assert all(float(m.lora_B.abs().max())==0 for m in self.model.action_model.modules() if isinstance(m,LoRALinear))
        adapted=self.predict_action(current,seed)
        modules=[]
        for name in self.action_lora_names:
            parent=self.model.action_model.get_submodule(name.rsplit('.',1)[0]);leaf=name.rsplit('.',1)[1]
            wrapper=getattr(parent,leaf);modules.append((parent,leaf,wrapper));setattr(parent,leaf,wrapper.base)
        try:base=self.predict_action(current,seed)
        finally:
            for parent,leaf,wrapper in modules:setattr(parent,leaf,wrapper)
        assert np.array_equal(adapted,base),'Zero-initialized action LoRA changes native head output'
        return {'zero_action_LoRA_equals_unwrapped_native_head':True,'compared_within_common_video_interface':True,'max_action_abs_difference':float(np.max(np.abs(adapted-base)))}

    @torch.no_grad()
    def predict_action(self,current,seed):
        self.e.transformer.eval();self.model.action_model.eval()
        features,_=self.action_conditioning_pass(current,seed)
        condition=self.policy_features(features[17],current)
        state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed(seed+1)
            dtype=self.model.action_model.dtype
            normalized=self.model.action_model.predict_action(condition.to(dtype),torch.from_numpy(state).cuda().to(dtype))[0,:,:len(self.adapter.stats['min'])].float().cpu().numpy()
        normalized=np.clip(normalized,-1,1);normalized[:,6]=np.where(normalized[:,6]<0.5,0,1)
        lo,hi=np.array(self.adapter.stats['min']),np.array(self.adapter.stats['max'])
        return np.where(self.adapter.stats.get('mask',np.ones_like(lo,dtype=bool)),0.5*(normalized+1)*(hi-lo)+lo,normalized)
