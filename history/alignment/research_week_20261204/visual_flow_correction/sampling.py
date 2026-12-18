"""Observe and intervene at the third native Euler velocity evaluation."""
import numpy as np
import torch

def body(task, pose, block, estimate):
    return np.r_[np.eye(10)[task],pose,np.eye(3)[block],np.asarray(estimate).reshape(-1)]

def infer(weights, arm, x, visual):
    x=(x-weights['xmean'])/weights['xscale']
    baseline=weights['bias']+x@weights['body']
    if arm!='body':
        prefix=arm+'_'
        z=(visual-weights[prefix+'zmean'])/weights[prefix+'zscale']-x@weights[prefix+'zx']
        baseline=baseline+(z@weights[prefix+'left'])@weights[prefix+'right']
    return np.clip(baseline,-weights['bound'],weights['bound']).reshape(8,7)

def flow(rt, obs, seed, memories, correction=None):
    head=rt.model.action_model
    native=head.native
    assert native.num_inference_timesteps==4
    trace={}
    def before(module,args):
        assert len(args)==2
        if len(trace)==0 and int(args[1].item())==int(native.num_timestep_buckets*.5):
            trace['x']=args[0][0,:,:7].float().clone()
    def after(module,args,out):
        if 'x' in trace and 'estimate' not in trace:
            trace['estimate']=(trace['x']-.5*out[0,-8:,:7].float()).cpu().numpy()
            if correction is not None:
                change=torch.as_tensor(correction(trace['estimate']),device=out.device,dtype=torch.float32)
                fixed=out.clone()
                fixed[0,-8:,:7]=(out[0,-8:,:7].float()-change/.5).to(out.dtype)
                return fixed
    pre=native.action_encoder.register_forward_pre_hook(before)
    post=native.action_decoder.register_forward_hook(after)
    try:
        state=np.stack([np.sin(obs.proprio),np.cos(obs.proprio)],axis=-1).reshape(1,1,-1)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                raw=head.predict_action(memories,torch.from_numpy(state).cuda().float())
        assert head.routing_trace==list(range(8))*4 and trace['estimate'].shape==(8,7)
        return raw[0,:,:7].float().cpu().numpy(),trace['estimate']
    finally:
        pre.remove();post.remove()
