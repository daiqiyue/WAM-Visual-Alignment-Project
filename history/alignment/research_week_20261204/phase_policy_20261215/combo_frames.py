from mbase import *
import multiprocessing as mp,gc
sys.path.insert(0,str(old.Y))
import replica
sys.path.insert(0,str(Z))
def make():
    from phase_fit_v2 import fit
    import predict
    check();verify('model.json')
    parent=old.read(old.Y/'cases.json');bench=get('trial/plan.json')
    r0=old.read('states.json.gz');r1=get('trial/states.json')
    past=parent['configs']+bench['cfgs']
    cfgs=[replica.make(8192+j)for j in range(64)]
    for k in ('lamps','material','camera'):assert len(set(json.dumps(r[k],sort_keys=True)for r in past+cfgs))==len(past)+64
    cases=[dict(seed=1215580000+1000*t+j,t=t,block=j)for t in T for j in range(64)]
    assert len({r['seed']for r in cases}-{r['seed']for r in r0+r1})==384
    tr=old.npget('actions.npz');aux=old.npget('training_targets.npz');cam=old.read('camera.json');full=ar('primitives.npz')
    old_w=old.npget('weights.npz');fits={};ids={};optics={}
    for t in T:
        c=cam[str(t)]
        for tag,subset in zip('fuv',[c['train'],c['train'][::2],c['train'][1::2]]):
            ctrl=fit(tr,subset)
            m=predict.fit(dict(c,train=subset),tr,aux)
            key=tag+str(t)+'_'
            np.testing.assert_allclose(ctrl['mean'],m['mean'],atol=1e-13,rtol=0)
            ctrl['mean']=m['mean']
            if tag=='f':
                for k,x in ctrl.items():np.testing.assert_array_equal(x,full['t'+key[1:]+k])
                for k,x in m.items():np.testing.assert_array_equal(x,old_w['t'+key[1:]+k])
            fits.update({key+k:x for k,x in ctrl.items()});ids[key[:2]]=subset
            optics.update({key+k:x for k,x in m.items()if k!='actual'})
    pack('combo_policy.npz',**fits);pack('combo_vision.npz',**optics)
    files=local('combo_protocol.md','combo_frames.py','replica.py','combo_render.sbatch','combo_policy.npz','combo_vision.npz','model.json','primitive.py','phase_fit_v2.py')
    files.update(take([old.Y/'templates.py',old.Y/'cases.json',Z/'fit.py',Z/'predict.py',Q/'lab.py',Z/'training_targets.npz']))
    put('combo_plan.json',dict(job=job(),files=files,rows=cases,configs=cfgs,templates=parent['templates'],episodes=ids))
    print('PASS locked',code('combo_plan.json'),{a:sum(len(ids[a+str(t)])for t in T)for a in 'fuv'})
def draw(r):
    if not hasattr(replica,'control'):replica.init()
    t=str(r['t']);s=replica.info[t];seed=r['seed'];cfg=replica.make(8192+r['block'])
    env,obs,s0=replica.lab.start(dict(s,seed=seed),replica.control)
    try:
        pos=replica.lab.pose(obs);init=replica.lab.state(env)
        a,ma=replica.replica(env,t,'clean',cfg)
        b,mb=replica.replica(env,t,'joint',cfg)
        noisy=replica.sensor(b,seed,cfg['camera'])
        np.testing.assert_array_equal(noisy,replica.sensor(b,seed,cfg['camera']))
        assert all(np.any(x!=y)for x,y in zip(a,b))
        rgb=np.stack([a,noisy])[:,:,::-1,::-1].copy()
        assert init==replica.lab.state(env)and max(ma,mb)<1.5
        assert rgb.dtype==np.uint8 and rgb.shape==(2,2,128,128,3)
        return dict(r,pose=pos,reset=s0,initial=init,images=list(map(digest,rgb)),repeat=[ma,mb],pre_noise=digest(b)),rgb
    finally:env.close();gc.collect()
def run(mode):
    if mode=='make':return make()
    check();spec=verify('combo_plan.json');pilot=mode=='pilot'
    tag='pilot'if pilot else str(os.environ['SLURM_ARRAY_TASK_ID'])
    if not pilot:assert verify('frame_pilot.json')['contract']==code('combo_plan.json')
    items=[r for r in spec['rows']if (r['block']==0)==pilot and (pilot or r['t']==T[int(tag)])]
    assert len(items)==(6 if pilot else 63)
    for v in items:assert replica.make(8192+v['block'])==spec['configs'][v['block']]
    with mp.get_context('spawn').Pool(min(len(items),int(os.environ['SLURM_CPUS_PER_TASK'])))as pool:
        out=list(pool.imap(draw,items))
    filename='view_'+tag+'.npz'
    pack(filename,rgb=np.stack([x[1]for x in out]))
    put('frame_'+tag+'.json',dict(job=job(),rows=[x[0]for x in out],contract=code('combo_plan.json'),files=local(filename,'combo_frames.py','replica.py')))
    print('PASS render',tag,len(out))
if __name__=='__main__':run(sys.argv[1])