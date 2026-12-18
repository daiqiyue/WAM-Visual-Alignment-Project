"""Descriptive panel sensitivity. Never exclude a start from primary scoring."""
from estimand import *
from geometry import sources
def compare():
    cpu()
    base=D.parent/'site_value_20261214'
    if (D/'previous_controls.csv.gz').is_file():base=D
    bank,meta=sources()
    totals=[];detail=[]
    for label,file,truth in [('old',base/('previous_controls.csv.gz'if base==D else 'dev_controls.csv.gz'),base/('previous_geo.json.gz'if base==D else 'dev_geo.json.gz')),('fresh',D/'localization.csv.gz',D/'labels.json.gz')]:
        entries=rows(str(file));geo={r['seed']:r for r in read(str(truth))}
        stats={}
        for y in entries:
            t=int(y['task']if label=='fresh'else y['t'])
            seed=int(y['seed']if label=='fresh'else y['e'])
            for k in (A if label=='old' else [y['arm']]):
                p=stats.setdefault((seed,k,'edited'if y['view']!='clean'else 'clean'),[])
                p.append(float(y[k]if label=='old'else y['xy_mm2']))
        for scope in ('clean','edited'):
            for k in A:
                data=[]
                for seed,g in geo.items():
                    assert len(stats[seed,k,scope])==(6 if scope=='edited'else 2)
                    t=g['t'];pos=np.array(g['truth'])
                    orig=np.stack([bank[i]['points']for i in meta[str(t)]['train']])
                    mid=np.median(orig,axis=0)
                    delta=np.linalg.norm(pos[:,:2]-mid[:,:2],axis=-1)*1000
                    j=delta.argmax()
                    data.append(dict(panel=label,part=scope,arm=k,t=t,seed=seed,mm2=np.mean(stats[seed,k,scope]),farthest=meta[str(t)]['names'][j],distance_from_train_median_mm=delta[j],max_height_diff_mm=np.max(np.abs(pos[:,2]-mid[:,2]))*1000))
                detail.extend(data)
                x=np.array([r['mm2']for r in data]);assert len(x)==768
                top=np.argsort(x)[::-1]
                q=data[top[0]]
                totals.append(dict(panel=label,part=scope,arm=k,avg=np.mean(x),median=np.median(x),p90=np.quantile(x,.9),p99=np.quantile(x,.99),max=x.max(),largest_fraction=x.max()/x.sum(),top8_fraction=x[top[:8]].sum()/x.sum(),peak_task=q['t'],peak_seed=q['seed'],peak_object=q['farthest'],peak_offset=q['distance_from_train_median_mm'],peak_z_abs=q['max_height_diff_mm']))
    table('geometry_sensitivity.csv',totals)
    table('reset_diagnostic.csv.gz',detail)
    print('PASS',len(detail))
if __name__=='__main__':compare()
