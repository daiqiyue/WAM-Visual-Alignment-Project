from joint import *
import tempfile
from guide_sampler import decode
def probe(rt,obs,seed,w,torch,first=False):
    rt.model.eval()
    head=rt.model.action_model;net=head.native
    assert net.num_inference_timesteps==4
    stats=rt.adapter.stats
    scale=np.where(stats.get('mask',np.ones(7,dtype=bool)),(np.array(stats['max'])-stats['min'])/2,1.)
    features,_=rt.action_conditioning_pass(obs,seed)
    memories=rt.memories(features,obs)
    assert len(memories)==8 and all(x.shape[1]==784 for x in memories)
    state=np.stack([np.sin(obs.proprio),np.cos(obs.proprio)],axis=-1).reshape(1,1,-1)
    response=w.cumsum()[::-1]
    axis=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    def one(stage,r):
        command=np.outer(response,.005*r)/(response@response)
        q={'i':0}
        def before(module,args):
            q['i']+=1
            if q['i']==4:q['entry']=args[0][0,:,:7].float().clone()
            if q['i']==3:q['middle']=args[0][0,:,:7].float().clone()
        def after(module,args,u):
            if q['i']==4:q['last']=u[0,-8:,:7].float().clone()
            if q['i']==stage:
                v=u.clone()
                delta=torch.as_tensor(4*command/scale[:2],device=u.device,dtype=torch.float32)
                v[0,-8:,:2]=(u[0,-8:,:2].float()-delta).to(u.dtype)
                return v
        a=net.action_encoder.register_forward_pre_hook(before)
        b=net.action_decoder.register_forward_hook(after)
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    y=head.predict_action(memories,torch.from_numpy(state).cuda().float())
        finally:a.remove();b.remove()
        assert head.routing_trace==list(range(8))*4 and q['i']==4
        z=[q[k].cpu().numpy()for k in ['middle','entry','last']]
        return np.stack(z+[y[0,:,:7].float().cpu().numpy()])
    ref=one(0,axis[0])
    if first:np.testing.assert_array_equal(rt.predict_action(obs,seed),decode(ref[-1],stats))
    values=np.array([[one(h,v)for v in axis]for h in [3,4]])
    assert np.isfinite(values).all()
    assert np.all(values[:,:,0]==ref[0])and np.all(values[1,:,1:3]==ref[1:3])
    assert np.all(values[0,:,1,:,2:]==ref[1,:,2:])
    return ref,values,scale
def main():
    torch=gpu()
    from continue_native import restore_runtime
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from wrappers.models import CurrentObservation
    assert live_allocation()['JobId']==job()
    constraint=load0('probe_inputs.json')
    assert hh('probe_input.npz')==constraint['files'][str(F/'probe_input.npz')]
    config=read(D/'native_panel/slot_0.json')
    assert sha(config['checkpoint']['path'])==config['checkpoint']['sha256']==CK
    inputs=db('probe_input.npz')
    frozen=confirm('frozen.json');cal=confirm('calibration.json')
    w=np.asarray(cal['w']);refs=[];alt=[]
    with tempfile.TemporaryDirectory()as folder,torch.no_grad():
        policy,fp=restore_runtime(config,Path(folder)/'runtime')
        for i,r in enumerate(constraint['frames']):
            vals=[inputs[f"e{r['e']}_{r['k']}_"+n]for n in ('image','wrist_image','p')]
            assert [digest(j)for j in vals]==r['hashes']
            obs=CurrentObservation(*vals,r['instruction'])
            v=policy.reset();assert v['counter']==v['reference_cache_entries_after']==0
            h0,h1=torch.get_rng_state(),torch.cuda.get_rng_state()
            base,cand,scale=probe(policy.runtime,obs,r['seed'],w,torch,i<2)
            assert torch.equal(h0,torch.get_rng_state())and torch.equal(h1,torch.cuda.get_rng_state())
            refs.append(base);alt.append(cand)
            if (i+1)%10==0:print('read',i+1,flush=True)
        assert fp(policy.runtime.model)==config['point']['fingerprint']
    assert len(alt)==84
    npz(F/'probe_tensors.npz',base=refs,arms=alt,scale=scale,w=w)
    files=keys(['probe_inputs.json','calibration.json','probe_tensors.npz','actor_probe.py','probe.sbatch','guide_sampler.py','frozen.json',old.W/'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py'])
    put('probe_pass.json',dict(job=job(),files=files,checkpoint=CK,peak=torch.cuda.max_memory_allocated(),frames=len(alt)))
    print('PASS controlled responses',scale)
if __name__=='__main__':main()