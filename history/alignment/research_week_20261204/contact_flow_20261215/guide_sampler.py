"""In-sampler guidance at the third velocity evaluation. No gradients or weight changes."""
import numpy as np
from grasp_field import guide
def decode(raw,stats,binary=True):
    z=np.clip(raw,-1,1)
    if binary:z[:,6]=np.where(z[:,6]<.5,0,1)
    lo,hi=np.array(stats['min']),np.array(stats['max'])
    return np.where(stats.get('mask',np.ones_like(lo,dtype=bool)),.5*(z+1)*(hi-lo)+lo,z)
def act(rt,obs,seed,past,centers,pts,w,check):
    import torch
    rt.model.eval();head=rt.model.action_model;net=head.native
    assert net.num_inference_timesteps==4
    features,_=rt.action_conditioning_pass(obs,seed)
    memories=rt.memories(features,obs)
    assert len(memories)==8 and all(x.shape[1]==784 for x in memories),[x.shape for x in memories]
    state=np.stack([np.sin(obs.proprio),np.cos(obs.proprio)],axis=-1).reshape(1,1,-1)
    stats=rt.adapter.stats
    slope=np.where(stats.get('mask',np.ones(7,dtype=bool)),(np.array(stats['max'])-stats['min'])/2.,1.)[:2]
    assert np.all(slope>0)
    def sample():
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=head.predict_action(memories,torch.from_numpy(state).cuda().float())
        assert head.routing_trace==list(range(8))*4
        x=y[0,:,:7].float().cpu().numpy()
        assert x.shape==(8,7) and np.isfinite(x).all()
        return decode(x,stats)
    def run(enable):
        z={'count':0}
        def before(module,args):
            z['count']+=1
            if z['count']==3:
                assert int(args[1].item())==int(net.num_timestep_buckets*.5)
                z['x']=args[0][0,:,:7].float().clone()
            if z['count']==4:z['last']=args[0][0,:,:7].float().clone()
        def after(module,args,out):
            if z['count']!=3:return
            vel=out[0,-8:,:7].float()
            est=(z['x']-.5*vel).cpu().numpy()
            proposal=decode(est,stats,False)[:,:3]
            dx,info=guide(obs.proprio,past,proposal,centers,pts,w)
            z.update(dx=dx,proposal=proposal,info=info)
            if enable and np.any(dx):
                v=out.clone()
                v[0,-8:,:2]=(vel[:,:2]-torch.as_tensor(4*dx/slope,dtype=torch.float32,device=out.device)).to(out.dtype)
                z['effective']=((vel[:,:2]-v[0,-8:,:2].float())*.25).cpu().numpy()*slope
                return v
        a=net.action_encoder.register_forward_pre_hook(before)
        b=net.action_decoder.register_forward_hook(after)
        try:y=sample()
        finally:a.remove();b.remove()
        assert z['count']==4
        return y,z
    guided,tr=run(True)
    enabled='effective'in tr
    if enabled or check:
        orig,base=run(False)
        assert torch.equal(tr['x'],base['x'])
        np.testing.assert_array_equal(tr['proposal'],base['proposal'])
        if check:np.testing.assert_array_equal(orig,sample())
        diff=(tr['last']-base['last']).cpu().numpy()
        assert not np.any(diff[:,2:])
        if not enabled:np.testing.assert_array_equal(orig,guided)
    else:orig=guided;diff=np.zeros((8,7))
    changed=diff[:,:2]*slope
    return guided,dict(p=obs.proprio,seed=seed,raw=orig,proposal=tr['proposal'],info=tr['info'],requested=tr['dx'],effective=tr.get('effective',np.zeros_like(changed)),entered=changed,output=guided,check=check)
