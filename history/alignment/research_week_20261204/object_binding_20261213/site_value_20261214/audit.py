"""Check direct contrast signs, selected labels, and conditional random routing."""
from value import *
from collections import defaultdict
from itertools import combinations
def paired(val,ys,op):
    cells=defaultdict(list)
    for r in val:cells[r['t'],r['e'],r['f']].append(r)
    assert len(cells)==84
    examples=[];gap=rank=opp=0
    for (t,e,f),(a,b)in cells.items():
        assert a['donor']!=b['donor'] and all(a[k]==b[k]for k in ['image','equal','orig','pose'])
        y,v=(np.array(ys[str(r['id'])]['y'])for r in (a,b))
        diff=[(j,k)for j,k in combinations(range(len(y)),2)if (y[k]-y[j])*(v[k]-v[j])<0]
        opposite=sum((j^k).bit_count()==1 for j,k in diff)
        gain=int(y.max()+v.max()-(y+v).max())
        gap+=gain;rank+=int(len(diff)>0);opp+=int(opposite>0)
        examples.append(dict(t=t,e=e,f=f,first=a['id'],second=b['id'],donor1=a['donor'],donor2=b['donor'],conflicts=len(diff),one_site=opposite,oracle_gap=gain,switch1=''.join(map(str,y)),switch2=''.join(map(str,v))))
    table('motion_pairs.csv',examples)
    return dict(pairs=len(examples),opposite=rank,one_site=opp,incompatible=gap)
def audit():
    cpu();check('lock.json');check('train_inputs.json');check('eval_inputs.json');check('trained.json')
    from spatial import Optics
    op=Optics().restore();val=read('validation_obs.json.gz');ys=read('validation_labels.json.gz')
    info=paired(val,ys,op)
    print(info)
    p=read('fixed_predictions.json.gz');q=rows('full.csv');geom=rows('validation_geometry.csv.gz')
    alt=[];count=0;train=read('training_scores.json.gz')
    for k in SCORES:
        X=[];Y=[]
        for v in train:
            X.extend(np.clip(np.array(v['z'][k])/25,-4,4)*np.sqrt(v['w']))
            Y.extend(np.array(v['a'])*np.sqrt(v['w']))
        b=np.linalg.lstsq(np.reshape(X,(-1,1)),Y,rcond=None)[0][0]
        if k!='size':b=max(0,b)
        assert abs(b-read('coefficients.json')['slope'][k])<1e-12
    for r,rec,z,u in zip(val,p,q,geom):
        assert int(z['id'])==r['id']==rec['id']==int(u['id'])
        m=len(op.group(r['t']));y=np.array(ys[str(r['id'])]['y']);a=[]
        for j in range(m):
            d=[y[i+(1<<j)]-y[i]for i in range(len(y))if ((i>>j)&1)==0]
            count+=len(d);a.append(np.mean(d)/2)
        a=np.array(a);b=np.array(rec['p']['wrist']);diff=((a-b)**2).sum()-(a*a).sum()
        assert abs(diff-float(z['wrist_zero']))<1e-12
        assert min(abs(b))>1e-12
        idx=sum(1<<j for j in range(m)if b[j]>0)
        assert idx==int(z['wrist_mask'])==int(u['wrist_mask'])
        assert int(z['wrist_ok'])==y[idx]
        alt.append(dict(t=r['t'],e=r['e'],diff=diff,change=y[idx]-y[0]))
    boot=report(reduce(alt,['diff','change']))['results']
    for a,b in [('diff','wrist_zero'),('change','wrist_eq')]:
        for k in ('mean','lo','hi'):
            assert abs(boot[a][k]-read('full_summary.json')['results'][b][k])<1e-12
    assert not read('full_summary.json')['launch']
    info.update(nedges=count)
    obs=read('dev_obs.json.gz');actual=read('dev_outcomes.json.gz')
    exposure=read('exposure.json.gz')
    endpoints=rows('dev_endpoints.csv.gz')
    summary=read('endpoints.json')
    cells=defaultdict(list);ix=0;out=[]
    for i,(r,y,(m,j),row)in enumerate(zip(obs,actual,exposure,endpoints)):
        assert int(row['id'])==r['id']==i
        assert sorted(map(int,y))==m
        assert list(map(tuple,j))==[(a,b)for a,b in combinations(m,2)if bin(a^b).count('1')==1]
        ix+=len(j)
        assert m[-1]==(1<<len(op.group(r['t'])))-1
        assert int(row['wrist_ok'])==y[str(m[-1] if int(row['wrist_choose']) else 0)]
        cells[r['t'],r['f'],r['view']].append(row)
    assert ix==7228 and len(cells)==48 and all(len(c)==128 for c in cells.values())
    info.update(panel_edges=ix)
    for (t,f,v),items in cells.items():
        for row in items:
            new=dict(t=t,e=int(row['e']),view=v,f=f)
            dy=int(row['original'])-int(row['equal'])
            for model in ('wrist','xy','kernel','main'):
                # Matched random routing assigns another start's choice in this stratum.
                use=model+'_choose';s=sum(int(x[use])for x in items)
                rho=(s-int(row[use]))/(len(items)-1)
                new[model+'_perm']=dy*rho
                new[model+'_excess']=dy*(int(row[use])-rho)
            out.append(new)
    table('specificity.csv.gz',out)
    results={}
    for key,s in [('panel',out),('edited',[a for a in out if a['view']!='clean'])]+[(v,[a for a in out if a['view']==v])for v in V]:
        res=report(reduce(s,list(out[0])[4:]))
        for k in ('wrist','xy','kernel','main'):
            assert abs(res['results'][k+'_excess']['mean']+res['results'][k+'_perm']['mean']-summary[key]['results'][k+'_eq']['mean'])<1e-10
        results[key]=res
        
    # Recompute BOTH cell margins per bootstrap draw, retaining fold and view pairing.
    rng=np.random.default_rng(14122651)
    mix=np.zeros((20000,4,4))
    for t in T:
        draws=rng.integers(128,size=(20000,128))
        wc=np.zeros((20000,128));np.add.at(wc,(np.arange(len(wc))[:,None],draws),1./128)
        order=None
        for f in (0,1):
            for j,v in enumerate(V):
                c=sorted(cells[t,f,v],key=lambda z:int(z['e']))
                ids=[int(z['e'])for z in c]
                if order is not None: assert ids==order
                order=ids
                dy=np.array([int(z['original'])-int(z['equal'])for z in c])
                score=np.array([[int(z[k+'_choose'])for k in ('wrist','xy','kernel','main')]for z in c])
                mix[:,j]+=128/127*((wc@(score*dy[:,None]))-(wc@score)*(wc@dy)[:,None])/12
    for key,vec in [('panel',mix.mean(1)),('edited',mix[:,1:].mean(1))]+[(v,mix[:,i])for i,v in enumerate(V)]:
        for j,h in enumerate(('wrist','xy','kernel','main')):
            lo,hi=np.quantile(vec[:,j],[.025,.975]);x=results[key]['results'][h+'_excess']
            x.update(lo=lo,hi=hi)
            if j==0:print('recomputed',key,100*x['mean'],100*lo,100*hi)
            pr=results[key]['results'][h+'_perm'];pr.pop('lo');pr.pop('hi')
    save('matched.json',results)
    save('audit.json',info)
    print('PASS paired finite differences, slope check, zero comparison, complete logged support and cell counts')
if __name__=='__main__':audit()
