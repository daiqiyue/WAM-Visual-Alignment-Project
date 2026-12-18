"""Complete released C0 with native action/video LoRA and a compulsory32-state interface."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from v3.runtime import V3Runtime
from v6.readout import tensor_digest
from v6.checkpoint import rng
from v34.verify_training import same_values
from v66_arps.state import PredictiveState,SupervisionHeads,StateActionExpert
from v66_arps.losses import state_loss
from v66_arps.controls import present_state_loss
from .teacher import Teacher
from .common import BASE,ASSETS,ARMS,plan,write,sha

class Runtime(V3Runtime):
    def __init__(self,out,arm,seed=0,inference=False):
        assert arm in ARMS
        identity=plan()
        assert sha(ASSETS/'teacher_stats.json')==identity['teacher_stats_sha256']
        super().__init__(out,'continued_baseline',rank=8,action_update='lora',seed=seed)
        self.mode='arps_'+arm;self.arm=arm;self.reference_cache={};self.required_layers=(8,17,27)
        native=self.model.action_model;native_sha=tensor_digest(native)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(67000+seed);torch.cuda.manual_seed_all(67000+seed)
            self.model.action_model=StateActionExpert(native,PredictiveState().cuda()).cuda()
            self.model.state_heads=SupervisionHeads().cuda()
        common_sha=hashlib.sha256((tensor_digest(self.model.action_model)+tensor_digest(self.model.state_heads)).encode()).hexdigest()
        self.model.action_model.routing_trace=[];self._observers=[]
        for j in range(8):
            def observe(module,args,kwargs,index=j):
                context=kwargs['encoder_hidden_states'];assert context.shape[1:]==(32,2048),context.shape
                self.model.action_model.routing_trace.append(index)
            self._observers.append(native.model.transformer_blocks[2*j].register_forward_pre_hook(observe,with_kwargs=True))
        self.teacher=None
        if arm!='none' and not inference:
            before=rng();self.teacher=Teacher();assert same_values(before,rng())
        self.initialization=dict(C0=self.c0['identity_sha256'],seed=seed,arm=arm,mode=self.mode,
            experiment_plan_sha256=identity['identity_sha256'],initial_native_action_sha256=native_sha,
            common_policy_and_heads_initial_sha256=common_sha,
            layers_zero_based_postblock=[8,17,27],state_tokens=32,state_width=512,
            action_base='releasedC0nativeBF16, rank8 actionLoRA',video_update='rank8videoLoRA',
            native_action_positions_and_normalization=True,teacher_in_policy_input=False,
            innovation_weight=0,teacher_stats_sha256=identity['teacher_stats_sha256'])
        write(Path(out)/'initialization.json',self.initialization)
        self.model.eval()

    def action_conditioning_pass(self,current,seed,layers=None):
        return super().action_conditioning_pass(current,seed,layers or self.required_layers)

    def train_mode(self):
        self.model.eval();self.e.transformer.train();self.model.action_model.train();self.model.state_heads.train()

    def action_loss(self,features,item):
        dtype=self.model.action_model.native.dtype
        actions=torch.from_numpy(item['actions'])[None].cuda().to(dtype)
        mask=torch.from_numpy(item['action_mask'])[None].cuda().float()
        state=torch.from_numpy(item['state'])[None].cuda().to(dtype)
        self.model.action_model.routing_trace=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.action_model(features,actions,mask,state,repeats=int(self.adapter.config.trainer.repeated_diffusion_steps))

    def representation_loss(self,states,targets):
        if self.arm=='none':return states.float().sum()*0,{}
        assert targets is not None
        current,future,valid,meta=targets
        with torch.autocast('cuda',dtype=torch.bfloat16):pred=self.model.state_heads(states)
        values=present_state_loss(pred,current,valid) if self.arm=='current' else state_loss(pred,current,future,valid)
        return values['total'],dict(absolute=float(values['absolute'].detach()),
            second=float(values.get('second_current',values.get('delta')).detach()),valid=valid[0].cpu().tolist(),target_metadata=meta)

    @torch.no_grad()
    def predict_action(self,current,seed):
        self.model.eval();features,_=self.action_conditioning_pass(current,seed)
        state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
        self.model.action_model.routing_trace=[]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                norm=self.model.action_model.predict_action(features,torch.from_numpy(state).cuda().to(self.model.action_model.native.dtype))
        norm=norm[0,:,:7].float().cpu().numpy();norm=np.clip(norm,-1,1);norm[:,6]=np.where(norm[:,6]<.5,0,1)
        lo,hi=np.array(self.adapter.stats['min']),np.array(self.adapter.stats['max'])
        return np.where(self.adapter.stats.get('mask',np.ones_like(lo,dtype=bool)),.5*(norm+1)*(hi-lo)+lo,norm)
