"""Post-hoc geometric controls shared by both panels. No new simulator commands."""
from support import *
from spatial import Optics
from value import base
def location(record,op,model):
    # Only inputs available at the first frame. Preserve height and all fixed coordinates.
    r=record
    assert not set(r)&{'y','truth','hit','goals'}
    g=op.group(r['t'])
    eq=np.asarray(r['equal'])
    mid=(eq+np.asarray(r['orig']))[:,:2]*500.
    x=np.clip(r['feat']/5,-4,4)
    u=x@np.array(model['residual'][0]);u0=x@np.array(model['residual'][1])
    loc=eq.copy()
    for j in g:loc[j,:2]=(mid[j]+u[j])*.001
    assert np.array_equal(loc[:,2],eq[:,2])
    ids=op.h['folds'][str(r['t'])][r['f']]['location']
    naive=np.mean([op.bank[i]['points'][:,:2]for i in ids],axis=0)*1000
    return loc,dict(continuous=loc[:,:2]*1000,equal=eq[:,:2]*1000,mean=naive,no_kernel=mid+u0,kernel=mid+r['feat'][:,:,0])
def score():
    cpu();check('lock.json');check('eval_inputs.json');check('trained.json')
    model=read('coefficients.json');op=Optics().restore();summary={}
    for name in ['validation','dev']:
        q=name=='validation'
        data=op.inputs(name)if q else read('dev_obs.json.gz')
        if not q:
            path=D/'weight_features.zip'
            if not path.exists():path=D.parent/'personal_archives_20261214'/path.name
            assert sha(path)==read('sources.json')[path.name]
            with zipfile.ZipFile(path)as z:
                for i,r in enumerate(data):
                    if i%8==0:
                        sid=r['e']
                        with np.load(io.BytesIO(z.read(f'features/{sid}.npz')))as h:grid=h['grid']
                    assert r['e']==sid
                    r['feat']=op.image(r['t'],r['f'],grid[i%4],np.array(r['pose']),np.array(r['equal']),np.array(r['orig']))
        preds=[location(r,op,model)for r in data]
        # Freeze unexecuted XY suggestions separately from the binary control tables.
        save(name+'_continuous.json.gz',[dict(id=r['id'],t=r['t'],e=r['e'],f=r['f'],view=r.get('view','demo'),xy_m=z[0][:,:2])for r,z in zip(data,preds)])
        truth=read('validation_labels.json.gz')if q else {x['seed']:x for x in read('dev_geo.json.gz')}
        check_rows=rows(name+'_geometry.csv.gz');tab=[]
        for r,(_,p),u in zip(data,preds,check_rows):
            y=np.array(truth[str(r['id'])if q else r['e']]['truth'])[:,:2]*1000
            t=r['t'];g=op.group(t)
            d=dict(t=t,e=r['e'],f=r['f'],view=r.get('view','demo'),id=r['id'])
            for key,x in p.items():
                d[key]=np.mean([((x[h]-y[h])**2).sum()/len(h)for h in g])
            for k in p:
                if k!='continuous':d['vs_'+k]=d['continuous']-d[k]
            assert abs(d['continuous']-float(u['xy_continuous']))<1e-8
            assert abs(d['equal']-float(u['xy_equal']))<1e-8
            tab.append(d)
        table(name+'_controls.csv.gz',tab)
        for part,subset in ([(name,tab)]if q else [('panel',tab),('edited',[x for x in tab if x['view']!='clean'])]+[(v,[x for x in tab if x['view']==v])for v in V]):
            v=report(reduce(subset,list(tab[0])[5:]));summary[part]=v
            print(part,*[round(v['results'][k]['mean'],3)for k in 'mean equal no_kernel kernel continuous'.split()])
    save('controls.json',summary)
    print('PASS position checks, fixed heights, proposal only')
if __name__=='__main__':score()
