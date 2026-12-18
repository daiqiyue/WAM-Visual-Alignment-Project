from mbase import *
from primitive import *
import simulate as sim
import tempfile,random,multiprocessing as mp
def real(q):
    return q['scope']=='plus'
def setup(mode):
    global work,tmp,factory,models,goals,init0
    tmp=tempfile.TemporaryDirectory()
    if mode=='plus':
        import replay_original as play
        factory=play.init(Path(tmp.name))
    else:factory=sim.lab.initlib(Path(tmp.name)/'sim')
    v=ar('primitives.npz')
    models={t:{k[3:]:x for k,x in v.items()if k.startswith(f't{t}_')}for t in T}
    goals=read(Q.parent/'registration_uncertainty/roles.json')
def launch(q):
    if not real(q):
        env,obs,_=sim.lab.start(q,factory,np.array(q['reset']))
        assert sim.lab.state(env)==q['initial']
        np.testing.assert_array_equal(sim.lab.pose(obs),q['pose'])
        return env,obs
    import torch
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP
    seed=q['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    env=factory(bddl_file_name=q['config']['virtual_bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    assert env.noise==0
    env.seed(seed);env.reset();env.set_init_state(official_state(q['config']))
    for i in range(10):obs,_,_,_=env.step(WARMUP)
    assert digest(env.get_sim_state())==q['initial'][0]
    return env,obs
def one(q,j):
    env,obs=launch(q)
    try:
        t=q['t'];a=arms[j];m=models[t]
        assert not env.check_success()
        xyz=sim.lab.pose(obs)
        traj=plan(m,xyz,np.array(q['offset'][j]))
        cmd=[];pos=[];cap=len(m['act'])
        assert 0<cap<=520
        for k in range(cap):
            now=sim.lab.pose(obs)
            u=step(traj,k,now)
            obs,_,done,_=env.step(u.tolist())
            pos.append(now);cmd.append(u)
            hit=bool(env.check_success())
            if hit or done:break
        if real(q):
            x=env.env;final=[int(x._eval_predicate(list(z)))for z in x.parsed_problem['goal_state']]
            end=digest(env.get_sim_state())
        else:
            final=[int(env.env._eval_predicate(p))for p in goals[str(t)]['goals']]
            end=sim.lab.state(env)[0]
        assert all(final)==hit and (len(pos)==cap or done or hit)
        U,P=np.stack(cmd),np.stack(pos)
        assert np.isfinite(U).all()and np.isfinite(P).all()and np.max(abs(U))<=1
        np.testing.assert_array_equal(U[:,6],m['act'][:len(U),6])
        stats=dict(id=q['id'],task=t,arm=a,n=len(U),cap=cap,hit=int(hit),done=int(done),final=final,initial=q['initial'][0],cmd=digest(U),pose=digest(P),terminal=end)
        return stats,U,P
    finally:env.close()
def run(item):
    q,mode=item
    ix=[0] if mode=='pilot'else range(4)
    vals=[one(q,i)for i in ix]
    if mode=='tech' or mode=='pilot'and q['seed']%1000==0:
        for i in reversed(ix):
            spec,u,p=one(q,i)
            assert vals[i][0]==spec
            np.testing.assert_array_equal(u,vals[i][1]);np.testing.assert_array_equal(p,vals[i][2])
    return vals
def perform(qs,mode,outname,contract):
    assert not (F/outname).exists()
    out=[];nc=min(int(os.environ['SLURM_CPUS_PER_TASK']),len(qs))
    print('executing',len(qs),mode,nc,flush=True)
    start=time.monotonic()
    with mp.get_context('spawn').Pool(nc,initializer=setup,initargs=(mode,))as pool:
        for j,v in enumerate(pool.imap(run,[(q,mode)for q in qs],chunksize=1)):
            out+=v
            if not (j+1)%40:print('finished',j+1,round(time.monotonic()-start,2),flush=True)
    records,u,p=zip(*out)
    buffer=dict(job=job(),lock=code(contract),rows=records,mode=mode)
    pack(outname,meta=np.frombuffer(json.dumps(buffer,separators=(',',':')).encode(),dtype=np.uint8),u=np.vstack(u),p=np.vstack(p))
    print('PASS simulated',outname,len(records),round(time.monotonic()-start,2))
    return records
def main():
    check();verify('model.json')
    mode=sys.argv[1]
    if mode=='pilot':
        cam=old.read(old.Y/'cases.json')['templates'];dx=old.npget('choices.npz')
        v=ar('primitives.npz');qs=[]
        for q in old.read('states.json.gz'):
            t=q['t'];j=q['seed']%1000
            if j>=4:continue
            xy=dx[f't{t}_pred'][4*j]
            offset=geometry(xy,v[f't{t}_mean'])
            qs.append(dict(q,scope='pilot',id=str(q['seed']),offset=offset,**cam[str(t)]))
        assert len(qs)==24
        files=local('model.json','run_phase.py')
        files.update(take([Z/'states.json.gz',Z/'choices.npz',old.Y/'cases.json',Q/'lab.py',Q.parent/'registration_uncertainty/roles.json']))
        put('pilot_lock.json',dict(files=files,cases=qs))
        runs=perform(qs,mode,'pilot.npz','pilot_lock.json')
        gate=sum(r['hit']for r in runs)
        put('pilot.json',dict(files=local('pilot_lock.json','pilot.npz'),solved=gate,proceed=bool(gate),count=len(runs),repeats=6))
        print('CHECK',gate,len(runs))
        return
    assert verify('pilot.json')['proceed']
    if mode=='plus':
        spec=verify('plus_lock.json');i=int(os.environ['SLURM_ARRAY_TASK_ID'])
        n=int(os.environ['SLURM_ARRAY_TASK_COUNT']);assert n==13
        perform(spec['cases'][i::n],mode,f'plus{i:02d}.npz','plus_lock.json')
        return
    spec=verify('lock.json');sel=lambda q:q['seed']%1000==0 and q['view']=='clean'
    qs=[q for q in spec['cases']if sel(q)==(mode=='tech')]
    if mode=='tech':
        assert len(qs)==6
        perform(qs,mode,'tech.npz','lock.json')
    else:
        assert (F/'tech.npz').exists() and mode=='custom' and len(qs)==3066
        i=int(os.environ['SLURM_ARRAY_TASK_ID']);n=int(os.environ['SLURM_ARRAY_TASK_COUNT'])
        perform(qs[i::n],mode,f'custom{i:02d}.npz','lock.json')
if __name__=='__main__':main()