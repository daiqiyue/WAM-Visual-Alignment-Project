from joint import *
import tempfile,random
from core import linesof
from rebuild import tocmd
import replay_original as sim
def physical(factory,r,state,seq,k,expected):
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP
    import torch
    seed=r['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    env=factory(bddl_file_name=r['virtual_bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    try:
        assert env.noise==0
        env.seed(seed);env.reset();env.set_init_state(official_state(r))
        for _ in range(10):ob,_,_,_=env.step(WARMUP)
        np.testing.assert_array_equal(env.get_sim_state(),state)
        p=[ob['robot0_eef_pos'].copy()]
        for u in seq[:k]:
            ob,_,done,_=env.step(u.tolist());p.append(ob['robot0_eef_pos'].copy())
            assert not done and not env.check_success()
        np.testing.assert_array_equal(p,expected[:k+1])
        anchor=digest(env.get_sim_state())
        for u in seq[k:]:
            ob,_,done,_=env.step(u.tolist());p.append(ob['robot0_eef_pos'].copy())
            if done or env.check_success():break
        return anchor,np.asarray(p)[k:]
    finally:env.close()
def local(factory,r,state,trial,arm,k,w):
    v,x=trial;idx=k//8
    assert len(x)>=k+8
    q=v['packets'][idx];site=np.array(q['info']['point'])
    raw=tocmd(q['raw']);command=x[k:k+8]
    request=np.array(q['requested'])
    direct=raw.copy();direct[:,:2]=np.clip(raw[:,:2]+request,-1.,1.)
    xy=raw.copy();xy[:,:2]=command[:,:2]
    observed=np.array(v['wrist']);anchors=set()
    paths={};labels=('guided','raw','direct','xy');seen={}
    for tag,packet in zip(labels,[command,raw,direct,xy]):
        pk=digest(packet)
        if pk not in seen:
            a,p=physical(factory,r,state,np.vstack([x[:k],packet]),k,observed)
            anchors.add(a);seen[pk]=p
        paths[tag]=seen[pk]
    assert len(anchors)==1
    np.testing.assert_array_equal(paths['guided'],observed[k:k+9])
    n=min(map(len,paths.values()))-1
    assert 1<=n<=8
    traj=np.stack([np.pad(paths[tag],((0,9-len(paths[tag])),(0,0)),constant_values=np.nan)for tag in labels])
    target=np.r_[np.cumsum(w[:n])[::-1],np.zeros(8-n)]@request*1e3
    origin=paths['raw'][n,:2]
    result=dict(case=v['case'],arm=arm,task=v['task'],view=v['view'],state=v['initial'],anchor=next(iter(anchors)),k=k,n=n,paths=len(seen),requested_mm=np.linalg.norm(target),strength=q['info']['strength'],clipped=int(np.any((raw[:,:2]+request)!=direct[:,:2])))
    for tag in ('guided','direct','xy'):
        to=paths[tag][n,:2]
        move=1000*(to-origin)
        result[tag+'_mm']=np.linalg.norm(move)
        result[tag+'_gain']=1000*(np.linalg.norm(origin-site)-np.linalg.norm(to-site))
        result[tag+'_dot']=float(move@target)
    result['leak_mm']=1e3*np.linalg.norm(paths['guided'][n,:2]-paths['xy'][n,:2])
    result['sqnorm']=float(target@target)
    return result,traj
import multiprocessing as mp
def single(args):
    cases,rr,c,w=args
    rows0=[];evidence={};missing=[]
    with tempfile.TemporaryDirectory()as td:
        factory=sim.init(Path(td))
        for c in [c]:
            r=cases[c];g=rr[c];s=tape(r)[1]
            assert set(g)==set('ALCB')
            first=[];anchors=set();stored={}
            for a,(v,x)in g.items():
                act=[8*i for i,z in enumerate(v['packets'])if z['info']['strength']>0]
                first.append(act[0]if act else None)
                if act and act[0]+8<=len(x):
                    k=act[0]
                    o,arr=local(factory,r,s,g[a],a,k,w)
                    stored[a,k]=(o,arr)
                    rows0.append(dict(scope='common',**o))
                    anchors.add(o['anchor']);evidence[c+'_'+a+'_common']=arr
            assert len(set(first))==1 and len(anchors)<=1
            if not anchors:missing.append([c,'common'])
            else:
                assert all(c+'_'+a+'_common'in evidence for a in 'ALCB')
                for a in 'ALC':
                    np.testing.assert_array_equal(evidence[c+'_'+a+'_common'][1],evidence[c+'_B_common'][1])
            v,x=g['B'];cl=np.flatnonzero(x[:,6]>0)
            stop=int(cl[0])if len(cl)else len(x)
            choices=[(float(z['info']['strength']),-8*i)for i,z in enumerate(v['packets'])if z['info']['strength']>0 and 8*i+8<=stop]
            if choices:
                k=-max(choices)[1]
                if ('B',k)in stored:o,arr=stored['B',k]
                else:o,arr=local(factory,r,s,g['B'],'B',k,w)
                rows0.append(dict(scope='approach',**o));evidence[c+'_B_approach']=arr
            else:missing.append([c,'approach'])
            print('forked',c,flush=True)
    return rows0,evidence,missing
def main():
    check()
    j=sys.argv[1]if len(sys.argv)>1 else os.environ['SLURM_ARRAY_TASK_ID']
    ticket=confirm(f'done_{j}.json')
    plan=confirm('frozen.json')
    assert ticket['plan']==hh('frozen.json')
    names=plan['pilot']if j=='pilot'else plan['groups'][int(j)]
    cases={r['case_id']:r for r in read('panel.json')['cases']}
    rr=defaultdict(dict)
    w=np.array(load0('calibration.json')['w'])
    for v,x in linesof(F/f'actions_{j}.bin'):
        assert digest(x)==v['executed']
        rr[v['case']][v['arm']]=(v,x)
    rows0=[];evidence={};missing=[]
    with mp.get_context('spawn').Pool(min(len(names),int(os.environ['SLURM_CPUS_PER_TASK'])))as pool:
        for o,q,m in pool.map(single,[({c:cases[c]},{c:rr[c]},c,w)for c in names]):
            rows0.extend(o);evidence.update(q);missing.extend(m)
    n=f'fork_{j}'
    table(n+'.csv',rows0);npz(F/(n+'.npz'),**evidence)
    put(n+'.json',dict(job=job(),files=keys([n+'.csv',n+'.npz','fork_protocol.md','fork_parallel.py','rebuild.py',f'done_{j}.json']),n=len(rows0),missing=missing))
    print('PASS fork',j,len(rows0),missing)
if __name__=='__main__':main()