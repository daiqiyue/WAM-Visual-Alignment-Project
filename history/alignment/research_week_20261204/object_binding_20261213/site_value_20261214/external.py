from spatial import Optics
from value import *
def external():
    cpu();check('lock.json');check('trained.json');check('eval_inputs.json');check('train_inputs.json')
    op=Optics().restore();model=read('coefficients.json');beta=read('main.json')['coefficients']
    inputs=read('dev_obs.json.gz');support=read('exposure.json.gz');dig=read('dev_checks.json')
    path=D/'weight_features.zip'
    if not path.exists():path=D.parent/'personal_archives_20261214'/path.name
    assert sha(path)==read('sources.json')[path.name]
    plans=[];seen={}
    with zipfile.ZipFile(path)as z:
        for i,r in enumerate(inputs):
            assert i==r['id']
            if i%8==0:
                s=r['e'];name=f'features/{s}.npz';raw=z.read(name)
                assert hashlib.sha256(raw).hexdigest()==dig[name]and s not in seen
                with np.load(io.BytesIO(raw))as blob:
                    panels=blob['grid'];seen[s]=blob['image'].tolist()
                assert panels.shape==(4,2,14,14,32)
            assert s==r['e'] and r['view']==V[i%4] and r['f']==(i%8)//4
            r['feat']=op.image(r['t'],r['f'],panels[i%4],np.array(r['pose']),np.array(r['equal']),np.array(r['orig']))
            out=predict(r,op,model,beta)
            assert sorted(set(out['choices'].values()))==support[i][0]
            plans.append(out)
    save('calls.json.gz',plans)
    print('PASS decisions',sha('calls.json.gz'),op.worst)
    ys=read('dev_outcomes.json.gz')
    geo={r['seed']:r for r in read('dev_geo.json.gz')}
    assert set(seen)==set(geo) and all(geo[s]['images']==seen[s]for s in seen)
    edges=[];tab=[];prior=0
    for i,(r,p,(logged,pairs),y)in enumerate(zip(inputs,plans,support,ys)):
        u=geo[r['e']];assert r['initial']==u['initial']and r['t']==u['t']
        a={int(k):v for k,v in y.items()};assert sorted(a)==logged
        t,e=r['t'],r['e'];g,w,d,m=base(r,op)
        gt=ceiling(r,op,u['truth'])
        truth=np.array(u['truth'])[:,:2]*1000-m
        uhat=np.array(p['u'])
        er=(truth-uhat)
        q=dict(id=i,t=t,e=e,f=r['f'],view=r['view'],donor=r['donor'],n=len(pairs),logged=len(a),equal=a[0],original=a[max(a)],end=(a[max(a)]-a[0])/2)
        q['wmm2_delta']=(((w@er)**2).sum()-((w@truth)**2).sum())/len(w)
        q['mm2_delta']=np.mean(local(g,er,er)-local(g,truth,truth))
        for k,v in zip(('wrist','xy'),gt):
            b=p['z'][k]
            q[k+'_geo_ref']=v@v
            q[k+'_geo_diff']=(v-b)@(v-b)-v@v
        for k,b in p['p'].items():
            mask=choose(b);lo=a.get(mask,0);hi=a.get(mask,1)
            q.update({k+'_mask':mask,k+'_lower':lo,k+'_upper':hi,k+'_lower_eq':lo-a[0],k+'_upper_eq':hi-a[0],k+'_missing':int(mask not in a),k+'_end_err':(b.sum()-q['end'])**2,k+'_end_diff':b.sum()**2-2*b.sum()*q['end']})
        tab.append(q)
        for j,mv in pairs:
            h=(j^mv).bit_length()-1;assert j+(1<<h)==mv
            y1=(a[mv]-a[j])/2
            dct=dict(id=i,t=t,e=e,f=r['f'],view=r['view'],j=j,k=mv,site=h,y0=a[j],y1=a[mv],change=y1)
            for k,b in p['p'].items():
                dct[k+'_err']=(b[h]-y1)**2
                dct[k+'_diff']=b[h]**2-2*b[h]*y1
            edges.append(dct)
    table('paired_edges.csv.gz',edges);table('panel.csv.gz',tab)
    out={'worst_mm':op.worst}
    for name,cond in [('all',V),('edited',V[1:])]+[(v,[v])for v in V]:
        sub=[r for r in tab if r['view']in cond];pairs=[r for r in edges if r['view']in cond]
        res=report(reduce(sub,list(tab[0])[6:]))
        rows_by_input={}
        for r in pairs:rows_by_input.setdefault(r['id'],[]).append(r)
        keys=list(pairs[0])[8:]
        per=[dict(t=l[0]['t'],e=l[0]['e'],**{k:np.mean([r[k]for r in l])for k in keys})for l in rows_by_input.values()]
        stats=report(reduce(per,keys))
        summary=dict(cases=len(sub),starts=len(set(r['e']for r in pairs)),logged=sum(r['logged']for r in sub),pairs=len(pairs),inputs=len(per),up=sum(int(r['change']>0)for r in pairs),down=sum(int(r['change']<0)for r in pairs))
        for k in PUBLIC:summary[k+'_missing']=sum(r[k+'_missing']for r in sub)
        out[name]=dict(coverage=summary,local=stats,panel=res)
        print(name,summary['pairs'],summary['inputs'],summary['starts'],summary['wrist_missing'],stats['results']['wrist_diff']['mean'])
    save('panel_summary.json',out)
if __name__=='__main__':external()
