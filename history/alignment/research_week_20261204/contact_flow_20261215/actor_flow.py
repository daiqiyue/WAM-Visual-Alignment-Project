from joint import *
from core import linesof,append
import tempfile,multiprocessing as mp,traceback,random,fcntl
from actor2 import receive
from grasp_field import params,ARMS
from guide_sampler import act
def cmd(z):
    u=z.copy();u[:,6]=np.where(u[:,6]<.5,1.,-1.)
    return u
def rollout(pipe,factory,r,arm,ref):
    from expanded_plus.environment import initialized,current_observation
    from wrappers.models import CurrentObservation
    h,s,orig,_=tape(r)
    with initialized(factory,r,10)as (env,obs):
        np.testing.assert_array_equal(env.get_sim_state(),s)
        values=current_observation(obs)
        assert [digest(j)for j in values]==[h['first'][k+'_sha256']for k in ('image','wrist','proprio')]
        assert env.language_instruction==h['first']['instruction']
        pipe.send(('geometry',*values));tag,geometry=pipe.recv()
        assert tag=='geometry' and geometry==ref
        actions=[];done=False;diverged=None;poses=[obs['robot0_eef_pos'].copy()]
        for idx in range(0,520,8):
            a,b,p=current_observation(obs);assert min(a.std(),b.std())>1
            pipe.send(('act',idx,CurrentObservation(a,b,p,env.language_instruction)))
            tag,pkt,raw=pipe.recv();assert tag=='packet'
            packet=cmd(pkt);native=cmd(raw)
            if diverged is None:
                assert idx<len(orig)
                np.testing.assert_array_equal(native[:len(orig)-idx],orig[idx:idx+8])
                if not np.array_equal(packet,native):diverged=idx
            for u in packet:
                obs,_,done,_=env.step(u.tolist());actions.append(u.copy())
                poses.append(obs['robot0_eef_pos'].copy())
                if done or env.check_success():break
            if done or env.check_success():break
        success=bool(env.check_success());x=np.array(actions)
        assert len(x)==520 or done or success
        if diverged is None:
            np.testing.assert_array_equal(x,orig)
            assert success==h['success']
        res=dict(case=r['case_id'],arm=arm,view=r['category'],task=r['train_id'],initial=digest(s),geometry=geometry,diverged=diverged,wrist=poses,executed=digest(x),steps=len(x),success=success,terminal=digest(env.get_sim_state()),reason='success'if success else 'simulator_done'if done else 'step_limit')
        return res,x
def render(conn,folder):
    try:
        from expanded_plus.environment import bind_renderer
        _,factory=bind_renderer(Path(folder)/'egl')
        conn.send(('ready',))
        while True:
            z=conn.recv()
            if z[0]=='stop':break
            conn.send(('done',*rollout(conn,factory,*z[1:])))
    except BaseException:
        conn.send(('error',traceback.format_exc()))
    finally:conn.close()
def full(pipe,r,arm,ref,geometry,policy,torch,cal,is_pilot):
    start=time.monotonic()
    reset=policy.reset();random.seed(7)
    assert reset['counter']==reset['reference_cache_entries_after']==0
    pipe.send(('case',r,arm,ref));packets=[]
    prior=np.empty((0,7))
    while True:
        msg=receive(pipe)
        if msg[0]=='done':break
        if msg[0]=='geometry':
            t=time.monotonic();s=geometry(r,*msg[1:]);elapsed=time.monotonic()-t
            assert s==ref
            pipe.send(('geometry',s))
            centers,targets,w=params(cal,r['train_id'],s['sites'])
            continue
        tag,k,current=msg
        assert tag=='act'and k==8*len(packets)==len(prior)
        v=7+k//8
        h0,h1=torch.get_rng_state(),torch.cuda.get_rng_state()
        packet,tr=act(policy.runtime,current,v,prior,centers,targets[ARMS.index(arm)],w,is_pilot and k==0)
        assert torch.equal(h0,torch.get_rng_state())and torch.equal(h1,torch.cuda.get_rng_state())
        packets.append(tr)
        prior=np.vstack([prior,cmd(packet)])
        pipe.send(('packet',packet,tr['raw']))
    _,meta,actual=msg
    np.testing.assert_array_equal(prior[:len(actual)],actual)
    assert len(packets)==(len(actual)+7)//8 and meta['executed']==digest(actual)
    meta.update(reset=reset,job=job(),lock=hh('frozen.json'),packets=packets,seconds=time.monotonic()-start,vision_s=elapsed)
    return meta,actual
def validate(z,x):
    assert z['lock']==hh('frozen.json')and z['executed']==digest(x) and z['steps']==len(x)
    assert len(z['wrist'])==len(x)+1 and len(z['packets'])==(len(x)+7)//8
    assert np.isfinite(x).all()
def run(slot):
    plan=confirm('frozen.json')
    if slot=='pilot':selection=plan['pilot']
    else:
        assert confirm('done_pilot.json')['plan']==hh('frozen.json')
        selection=plan['groups'][int(slot)]
    assert plan['arms']==ARMS and plan['checkpoint']==CK
    cases={r['case_id']:r for r in read('panel.json')['cases']}
    src=read('named_sites.json')['cases'];cal=confirm('calibration.json')
    ref={c:{t:src[c][t]for t in ['train','pixels','grid','sites']}for c in selection}
    torch=gpu()
    from continue_native import restore_runtime
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    assert live_allocation()['JobId']==job()
    config=read(D/'native_panel/slot_0.json')
    assert sha(config['checkpoint']['path'])==config['checkpoint']['sha256']==CK
    ctx=mp.get_context('spawn')
    print('selected',slot,selection,'allocated device',os.environ.get('SLURM_JOB_GPUS'))
    dest=F/f'actions_{slot}.bin'
    existing={}
    for z,x in linesof(dest):
        validate(z,x);assert z['case']in selection and z['arm']in ARMS
        ck=z['case'],z['arm']
        assert ck not in existing
        existing[ck]=z
    with tempfile.TemporaryDirectory()as folder,torch.no_grad():
        p,c=ctx.Pipe();pr=ctx.Process(target=render,args=(c,folder));pr.start();c.close()
        try:
            policy,fp=restore_runtime(config,Path(folder)/'runtime')
            from research_week_20261204.grasp_offset_transfer.visual_fit import Vision
            from predict import model,output,feature
            w=old.npget('weights.npz');ca=old.read('camera.json')
            hashes={k:v for k,v in old.read(L.parent/'joint_location/inputs.json')['hashes'].items()if 'dinov2-with-registers-base/'in k}
            assert hashes and all(old.sha(k)==s for k,s in hashes.items())
            vision=Vision()
            def predict_sites(r,a,b,p):
                t=r['train_id']
                grid=vision.grid([a,b]);m=model(t,w)
                z=feature(grid,p,ca[str(t)]['camera'],m['sites'])
                out=output(m,z[None])[0]
                assert out.shape==(2,4,2)and np.isfinite(out).all()
                return dict(train=t,grid=digest(grid),sites=out.tolist(),pixels=[digest(x)for x in [a,b,p]])
            print('policy and scene readout ready')
            assert receive(p)==('ready',)
            for cid in selection:
                for arm in ARMS:
                    if (cid,arm)in existing:continue
                    result,x=full(p,cases[cid],arm,ref[cid],predict_sites,policy,torch,cal,slot=='pilot')
                    validate(result,x);append(dest,result,x)
                    existing[cid,arm]=result
                    n=sum(np.any(v['entered'])for v in result['packets'])
                    print('RECORDED',cid,arm,n,'blocks guided',round(result['seconds'],2),'sec',flush=True)
            assert fp(policy.runtime.model)==config['point']['fingerprint']
        finally:
            if pr.is_alive():
                try:p.send(('stop',))
                except BrokenPipeError:pass
            pr.join(25)
            if pr.is_alive():pr.terminate();pr.join()
            p.close()
    assert len(existing)==4*len(selection)
    if slot=='pilot':
        for z in existing.values():
            assert z['packets'][0]['check']
            assert any(np.any(v['entered'])for v in z['packets'])
    put(f'done_{slot}.json',dict(job=job(),plan=hh('frozen.json'),files=keys([dest]),completed=len(existing),peak=int(torch.cuda.max_memory_allocated()),device=torch.cuda.get_device_name()))
    print('PASS rollout',slot,len(existing))
if __name__=='__main__':
    tag=sys.argv[1]if len(sys.argv)>1 else os.environ['SLURM_ARRAY_TASK_ID']
    assert tag=='pilot'or tag in [str(i)for i in range(12)]
    with (F/f'actions_{tag}.bin').open('ab')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (F/f'done_{tag}.json').exists()
        run(tag)