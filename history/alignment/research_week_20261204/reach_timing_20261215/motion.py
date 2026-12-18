from detector import *
from lag import X
import tempfile,random
import replay_original as play
def vector(history,packet,p,sites,w):
    assert len(history)%8==0 and packet.shape==(8,7)
    assert np.all(packet[:,6]<0)and np.all(history[:,6]<0)
    h=np.vstack([history[-7:],packet])
    forecast=np.asarray(p[:2],np.float64)+(X(h)[-8:]@w).sum(0)
    goals=np.array(sites)[:,::2]
    slot=int(np.argmin(np.linalg.norm(goals[0]-forecast,axis=1)))
    r=goals[:,slot]-forecast
    assert np.min(np.linalg.norm(r,axis=1))>1.e-9
    a=.0375*r/np.linalg.norm(r,axis=1)[:,None]
    return slot,forecast,a
def change(u,k,j,inc):
    assert j in [0,8]and k>=0
    v=u.copy();start=k+j
    if len(v)<start+8:return v,None
    ref=v[start:start+8,:2]+inc
    v[start:start+8,:2]=np.clip(ref,-1.,1.)
    return v,int(np.sum(v[start:start+8,:2]!=ref))
def seal():
    check();q=verify('native.json');verify('valid.json');guard();m=verify('frozen.json')
    tr=npget('verified_starts.npz');sites=read('named_sites.json')['cases'];w=np.array(read('lag_frozen.json')['w'])
    panel=read('panel.json')['cases'];key0={r['case']:r for r in csv0('native_episodes.csv')}
    records=[];sigs=[]
    for r in panel:
        c=r['case_id'];b=key0[c]
        h,s,u,_=tape(r)
        assert digest(u)==b['cmd']and b['initial']==digest(s)
        at=stream(u,r['train_id'],m)[0]['learned']
        assert str(at if at is not None else '')==b['learned']
        if at is None:continue
        k=at;end=k+8
        p=tr[c+'_wrist'][k].astype('float32')
        slot,f,inc=vector(u[:k],u[k:end],p,sites[c]['sites'],w)
        np.testing.assert_allclose(np.linalg.norm(inc,axis=1),.0375,atol=1.e-13,rtol=0)
        cl=int(b['cl'])if b['cl']else None
        stop=cl if cl is not None else min(len(u),k+16)
        assert k+8<=stop<=len(u) and len(u)>=k+16
        rec=dict(case=c,k=k,cl=cl,stop=stop,initial=digest(s),native=digest(u),wrist=digest(p),slot=slot,forecast=f,inc=inc,sites=sites[c]['sites'],category=r['category'],task=r['train_id'],mark=b['learned_mark'],arms={})
        for i,a in enumerate('AB'):
            for j,tm in [(0,'now'),(8,'later')]:
                v,clip=change(u,k,j,inc[i])
                assert clip is not None
                arm=a+'_'+tm
                delta=(X((v-u)[:stop])[k:stop]@w).sum(0)
                rec['arms'][arm]=dict(cmd=digest(v[:stop]),clip=clip,model_delta=delta,applied=min(8,max(stop-k-j,0)))
                sigs.append(dict(case=c,arm=arm,clip=clip,predicted_mm=np.linalg.norm(delta)*1000))
        records.append(rec)
    assert len(records)==32 and len({r['case']for r in records})==32 and all(v['cl']is not None for v in records)
    table('mechanical_predictions.csv',sigs)
    name=['local_protocol.md','motion.py','detector.py','score.py','frozen.json','native.json','valid.json','mechanical_predictions.csv','run.sbatch','tools0.py','measure.py']
    files=take([F/v for v in name]+[G/n for n in ['panel.json','verified_starts.npz','named_sites.json','lag_frozen.json','replay_original.py','lag.py']]+[E])
    put('motion.json',dict(job=job(),cases=records,files=files))
    print('PASS sealed',len(records),sum(v['clip'] for v in sigs),max(r['stop']-r['k']for r in records))
def pathrun(factory,r,s,u,k):
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP
    import torch
    seed=r['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    env=factory(bddl_file_name=r['virtual_bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    try:
        assert env.noise==0;env.seed(seed);env.reset();env.set_init_state(official_state(r))
        for _ in range(10):ob,_,_,_=env.step(WARMUP)
        np.testing.assert_array_equal(env.get_sim_state(),s)
        p=[ob['robot0_eef_pos'].copy()]
        for j,x in enumerate(u):
            if j==k:anchor=digest(env.get_sim_state())
            ob,_,done,_=env.step(x.tolist());p.append(ob['robot0_eef_pos'].copy())
            assert not done and not env.check_success()
        return anchor,np.array(p),digest(env.get_sim_state())
    finally:env.close()
def simulate(idx):
    check();lock=verify('motion.json')
    assert 0<=idx<8
    sel=lock['cases'][idx::8];assert len(sel)==4
    panel={r['case_id']:r for r in read('panel.json')['cases']}
    tr=npget('verified_starts.npz');w=np.array(read('lag_frozen.json')['w'])
    d={};raw=[]
    with tempfile.TemporaryDirectory()as tmp:
        factory=play.init(Path(tmp))
        for rec in sel:
            c=rec['case'];k=rec['k'];end=rec['stop'];r=panel[c]
            h,s,u,_=tape(r)
            assert digest(u)==rec['native'] and digest(s)==rec['initial']
            an,pos,final=pathrun(factory,r,s,u[:end],k)
            np.testing.assert_array_equal(tr[c+'_wrist'][:end+1],pos)
            d[c+'_N']=pos
            p=pos[k].astype('float32')
            j0,f,inc=vector(u[:k],u[k:k+8],p,rec['sites'],w)
            assert digest(p)==rec['wrist']and j0==rec['slot']
            np.testing.assert_array_equal(inc,rec['inc'])
            raw.append(dict(case=c,arm='N',anchor=an,cmd=digest(u[:end]),terminal=final))
            for a,z in rec['arms'].items():
                x,tm=a.split('_')
                v,clips=change(u,k,8*int(tm=='later'),inc['AB'.index(x)])
                assert digest(v[:end])==z['cmd']and clips==z['clip']
                b,q,y=pathrun(factory,r,s,v[:end],k)
                assert an==b
                offset=k+(8 if tm=='later'else 0)
                np.testing.assert_array_equal(q[:offset+1],pos[:offset+1])
                d[c+'_'+a]=q
                raw.append(dict(case=c,arm=a,anchor=b,cmd=digest(v[:end]),terminal=y))
            print('verified',c,k,end)
    d['meta']=np.frombuffer(json.dumps(dict(lock=code('motion.json'),job=job(),items=raw)).encode(),dtype='uint8')
    npz(F/f'phys{idx}.npz',**d)
    print('PASS simulation',idx,len(raw))
if __name__=='__main__':
    if sys.argv[1]=='lock':seal()
    else:simulate(int(os.environ.get('SLURM_ARRAY_TASK_ID',sys.argv[-1])))