"""Secondary localization and action traces. These choices do not change the fixed gate."""
from spatial import Optics
from value import *
def cases(r,pr,truth,op,model):
    g,w,d,mid=base(r,op)
    u=np.array(truth)[:,:2]*1000-mid
    estimate=np.array(pr['u'])
    eq=np.array(r['equal'])[:,:2]*1000-mid
    table=signs(len(g))
    move=np.zeros((len(table),len(mid),2))
    for j,s in enumerate(g):move[:,s]=table[:,j,None,None]*d[s]/2
    assert np.allclose(move[0],eq,atol=1e-8)
    def loss(u):
        return ((w@u)**2).sum(axis=(-1,-2))/len(w)
    pred=loss(move-estimate)
    actual=loss(move-u)
    idx=choose(np.array(pr['p']['wrist']))
    ideal=former.select(-actual)
    exact=former.select(-pred)
    proposed={'equal':move[0],'original':move[-1],'midpoint':0.*u,'continuous':estimate,
              'main':move[pr['choices']['main']],'wrist':move[idx],'true_min':move[ideal],
              'est_min':move[exact]}
    out=dict(t=r['t'],e=r['e'],id=r['id'],fold=r['f'],view=r.get('view','demo'),donor=r['donor'])
    for name,val in proposed.items():
        xy=np.mean(local(g,val-u,val-u))
        out['xy_'+name]=xy
        out['path_'+name]=loss(val-u)
        out['delta_'+name]=out['path_'+name]-actual[0]
    out['excess']=actual[idx]-actual[ideal]
    out['reduction']=actual[0]-actual[ideal]
    out['outside']=actual[ideal]-out['path_continuous']
    out['beyond']=int(out['outside']>1.e-9)
    out['wrist_correct']=int(actual[idx]<actual[0]-1e-9)
    out['wrist_worse']=int(actual[idx]>actual[0]+1e-9)
    out['wrist_changed']=int(idx!=0)
    out['wrist_exact_disagree']=int(idx!=exact)
    out['wrist_mask']=idx;out['true_min_mask']=ideal;out['est_min_mask']=exact
    return out
def process():
    cpu();check('trained.json');check('eval_inputs.json')
    op=Optics();model=read('coefficients.json')
    answer={}
    for name in ('validation','dev'):
        val=name=='validation'
        observations=read(name+'_obs.json.gz')
        calls=read('fixed_predictions.json.gz'if val else 'calls.json.gz')
        geo=read('validation_labels.json.gz')if val else {r['seed']:r for r in read('dev_geo.json.gz')}
        tab=[]
        for r,k in zip(observations,calls):
            assert r['id']==k['id']
            v=geo[str(r['id']) if val else r['e']]
            row=cases(r,k,v['truth'],op,model)
            if val:
                q=v['y']
                row['eq_success']=q[0]
                for who in ('wrist','true_min','est_min'):
                    j=row[who+'_mask']
                    row[who+'_ok']=q[j];row[who+'_change']=q[j]-q[0]
            tab.append(row)
        table(name+'_geometry.csv.gz',tab)
        for label,sub in ([(name,tab)]if val else [('panel',tab),('edited',[x for x in tab if x['view']!='clean'])]+[(v,[x for x in tab if x['view']==v])for v in V]):
            res=report(reduce(sub,list(sub[0])[6:]))
            count={k:sum(int(x[k])for x in sub)for k in ['beyond','wrist_correct','wrist_worse','wrist_changed','wrist_exact_disagree']}
            if val:
                for h in ('wrist','true_min','est_min'):
                    count[h]=sum(x[h+'_ok']for x in sub)
                    for diff in (-1,1):
                        count[h+str(diff)]=[x['id']for x in sub if x[h+'_change']==diff]
            res.update(count=count,n=len(sub))
            answer[label]=res
            print(label,count)
    save('geometry.json',answer)
if __name__=='__main__':process()
