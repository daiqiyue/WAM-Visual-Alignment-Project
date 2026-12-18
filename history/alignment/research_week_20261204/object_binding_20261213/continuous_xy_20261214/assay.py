"""Compare against all continuous blends under the scheduled XY path metric."""
from geometry import *
import shutil,subprocess,concurrent.futures as cf
node=os.environ.get('NODE') or shutil.which('node') or 'node'
def solve(arr):
    payload=''.join(json.dumps(x,allow_nan=False,separators=(',',':'))+'\n'for x in arr)
    proc=subprocess.run([node,str(D/'mixture.js')],text=True,input=payload,stdout=subprocess.PIPE,check=True)
    ans=[json.loads(line)for line in proc.stdout.splitlines()]
    assert len(ans)==len(arr)
    return ans
def study():
    cpu()
    assert hashfile('reference_coordinates.json.gz')==read('reconstruction.json')['reference']
    assert hashfile('routes.json.gz')==next(v for k,v in read('ready.json')['files'].items() if k.endswith('/routes.json.gz'))
    subprocess.run([node,str(D/'synthetic.js')],check=True)
    cases=read('routes.json.gz')
    original={(a['seed'],a['index']):a['original'] for a in read('reference_coordinates.json.gz')}
    bank,meta=sources()
    work=[]
    for c in cases:
        t=c['t'];seed=c['seed'];sites=meta[str(t)]['sites']
        for i in range(8):
            e,r,k=c['routes'][i*3:i*3+3]
            p=np.array(e['xyz']);a=np.array(original.pop((seed,i)))
            donor=e['donor'];w,src,cap=weights(donor);w=w[:cap:8,1:]
            delta=lambda x:1000*(np.array(x)[:,:2]-p[:,:2])
            heads=np.stack([delta(a),delta(p),delta(k['xyz'])])
            traj=lambda dx:(w@dx).ravel()/np.sqrt(len(w))
            # The mean squared norm over scheduled 2D targets is now an ordinary squared norm.
            vertices=np.stack([np.stack([(w[:,ids]@h[ids]).ravel()/np.sqrt(len(w)) for h in heads]) for ids in sites])
            full=traj(delta(r['xyz']))
            flat=vertices[:,[0,2]].reshape(-1,len(full)).T
            Q=np.linalg.qr(flat,mode='reduced')[0]
            assert np.max(abs(flat-Q@(Q.T@flat)))<1.e-8
            work.append((t,seed,i,donor,sites,p,w,heads,vertices,full,Q))
    assert not original and len(work)==6144
    projected=None
    for stage in ['project','oracle']:
        if stage=='oracle':
            assert hashfile('projected.json.gz')==read('projection_lock.json')['sha']
            projected=read('projected.json.gz')
            labels={c['seed']:np.array(c['truth'])for c in read('labels.json.gz')}
        args=[];targets=[]
        for j,(t,s,i,b,sites,p,w,heads,v,c,q)in enumerate(work):
            y=c if stage=='project'else (w@((labels[s][:,:2]-p[:,:2])*1000)).ravel()/np.sqrt(len(w))
            targets.append(y)
            args.append(dict(id=j,options=(v@q).tolist(),target=(q.T@y).tolist()))
        n=int(os.environ['SLURM_CPUS_PER_TASK'])
        with cf.ThreadPoolExecutor(max_workers=n)as pool:
            replies=[r for batch in pool.map(solve,[args[u::n]for u in range(n)])for r in batch]
        assert sorted(r['id']for r in replies)==list(range(6144))
        ans=[];peak=0.;mx=0.
        for r in sorted(replies,key=lambda z:z['id']):
            j=r['id'];t,s,i,b,sites,p,w,heads,v,c,q=work[j]
            y=targets[j];a=np.array(r['p'])
            assert a.shape==(len(sites),3)and np.min(a)>=0 and abs(a.sum(1)-1).max()<1.e-12
            fit=np.einsum('ijk,ij->k',v,a)
            raw=p.copy()
            for l,ids in enumerate(sites):raw[ids,:2]+=np.einsum('ijk,i->jk',heads[:,ids],a[l])*.001
            rec=(w@((raw[:,:2]-p[:,:2])*1000)).ravel()/np.sqrt(len(w))
            assert abs(fit-rec).max()<1e-9
            err=fit-y;loss=err@err
            gap=max(0.,float(2*(fit@err-(v@err).min(1).sum())))
            peak=max(gap,peak);assert gap<1e-8
            if stage=='project':
                ans.append(dict(seed=s,index=i,donor=b,xyz=raw,weight=a,mm2=loss,gap=gap,field=digest(displacement(b,np.array(cases[j//8]['pose']),raw))))
                continue
            pr=projected[j];assert pr['seed']==s and pr['index']==i and pr['donor']==b
            z=np.einsum('ijk,ij->k',v,np.asarray(pr['weight']))
            h=c-z;d=np.linalg.norm(h);err_c=(c-y)@(c-y);err_p=(z-y)@(z-y)
            assert abs(d*d-pr['mm2'])<1.e-8
            ker=v[:,2].sum(0);err_k=(ker-y)@(ker-y)
            low=max(0.,loss-gap)
            assert low<=min(y@y,err_k,err_p)+1.e-8
            # Supporting halfspace gives a bound even for a nonoptimal normal vector.
            normal=h/d if d>1.e-9 else np.zeros_like(h)
            margin=max(0.,float(normal@y-(v@normal).max(1).sum()))
            assert margin**2<=loss+1.e-8
            flag=int(err_c+1e-8<low)
            half=int(2*np.sqrt(err_c)+1e-7<np.sqrt(max(0.,d*d-pr['gap'])))
            angle=int(err_c+1e-8<margin**2)
            assert half<=flag and angle<=flag
            ans.append(dict(task=t,seed=s,fold=i//4,view=V[i%4],donor=b,continuous=err_c,kernel=err_k,equal=y@y,
                            projected=err_p,best_mix=loss,lower=low,opt_gap=gap,outside_mm=d,beats_all=flag,
                            inside=int(d<1e-6),improves_projection=int(err_c+1e-8<err_p),worse_projection=int(err_p+1e-8<err_c),
                            radius=half,directional=angle))
        print('PASS',stage,len(ans),peak,flush=True)
        if stage=='project':
            put('projected.json.gz',ans)
            put('projection_lock.json',dict(sha=hashfile('projected.json.gz'),count=6144,dual_gap=peak,contract={n:hashfile(n) for n in ['assay.py','mixture.js','blend_plan.md','routes.json.gz','reference_coordinates.json.gz']}))
        else:
            table('blend_geometry.csv.gz',ans);summarize(ans,peak)
def summarize(data,peak):
    log=rows('rollouts.csv.gz')
    labels={(int(u['seed']),int(u['fold']),u['view'],u['arm']):int(u['success'])for u in log}
    geo={(int(u['seed']),int(u['fold']),u['view'],u['arm']):float(u['path_mm2'])for u in rows('localization.csv.gz')}
    for r in data:
        k=r['seed'],r['fold'],r['view']
        for a in A:
            assert abs(geo[k+(a,)]-r[a])<1e-7
            r[a+'_ok']=labels[k+(a,)]
    stat=[];split=[]
    for task in ['all',*T]:
        for view in V[:5]:
            sel=[r for r in data if (r['task']==task or task=='all')and (r['view']==view or(view=='edited'and r['view']!='clean'))]
            summary=dict(task=task,view=view,n=len(sel))
            for name in 'continuous kernel equal projected best_mix outside_mm'.split():summary[name]=np.mean([r[name]for r in sel])
            for name in 'beats_all inside improves_projection worse_projection radius directional'.split():summary[name]=sum(r[name]for r in sel)
            stat.append(summary)
            for flag in [0,1]:
                z=[r for r in sel if r['beats_all']==flag]
                for a in ['equal','kernel']:
                    diffs=np.array([r['continuous_ok']-r[a+'_ok']for r in z])
                    split.append(dict(task=task,view=view,against=a,beats_all=flag,n=len(z),gain=int((diffs>0).sum()),loss=int((diffs<0).sum()),net=int(diffs.sum())))
    table('blend_summary.csv',stat);table('blend_pairs.csv',split)
    vals=np.array([[r['beats_all'],r['projected']-r['continuous'],r['best_mix']-r['continuous']]for r in data]).reshape(6,128,2,4,3)
    mean,lo,hi=intervals(extended(vals).mean(2))
    put('blend.json',dict(n=len(data),peak_gap=peak,metrics=['beats_all','projected_minus_continuous','best_mix_minus_continuous'],views=V,mean=mean,lo=lo,hi=hi))
    print(stat[4])
if __name__=='__main__':study()
