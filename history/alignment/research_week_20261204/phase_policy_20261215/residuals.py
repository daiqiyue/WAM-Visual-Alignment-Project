from mbase import *
from primitive import geometry
import predict
def main():
    check();verify('model.json');m0=verify('combo_plan.json')
    w=ar('combo_vision.npz');v=old.npget('val_images.npz');train=old.npget('actions.npz');meta=old.read('camera.json')
    labels=old.npget('training_targets.npz');lib=old.read(old.Y/'library.json')
    directory=Z/'grasp_targets_20261215'
    rows0=[];controls=[];files=local(Path(__file__).name,'combo_plan.json','risk_note.md')
    files.update(take([Z/'training_targets.npz',Z/'val_images.npz',old.Y/'library.json']))
    maxerr=0
    for t in T:
        source=old.J/'scene_visual/bank_7557976'/f'task_{t}'
        targets=source/'validation_labels.json';d=read(targets);assert sha(targets)==read(source/'verified.json')['labels']
        a=directory/f'val{t}.npz';b=directory/f'val{t}.json'
        assert sha(a)==read(b)['hash'];val=npget(a);files.update(take([a,b,targets]))
        c=meta[str(t)];idx=c['val'];n=len(idx)
        for tag in 'fuv':
            stem=tag+str(t)
            mm={k[3:]:z for k,z in w.items()if k.startswith(stem+'_')}
            ids=m0['episodes'][stem]
            order,=set(int(labels[f'e{e}_order'])for e in ids)
            slots=np.asarray(lib[str(t)]['targets'])[::1-2*order].reshape(4)
            grip,grid,tx=predict.examples(dict(c,train=ids),train)
            xy=np.stack([labels[f'e{e}_target']for e in ids])
            X=np.stack([predict.feature(v[f'e{e}_grid'],v[f'e{e}_init'],c['camera'],mm['sites'])for e in idx])
            pred=predict.output(mm,X);offset=grip-xy;G=xy-xy.mean(0);E=offset-offset.mean(0)
            for j in range(4):
                z=tx[:,j]-tx[:,j].mean(0)
                K=z@z.T;lam=.1*np.trace(K)/len(ids)
                H=np.linalg.solve(K+lam*np.eye(len(ids)),z@(X[:,j]-tx[:,j].mean(0)).T).T
                H-=H.mean(1,keepdims=True)
                for i,e in enumerate(idx):
                    y=val[f'e{e}_pose'][val[f'e{e}_ix'][j],:2]
                    real=np.asarray(d[str(e)])[slots[j],:2]+offset[:,j].mean(0)
                    vec=geometry(pred[i],mm['mean'])[:,j];a0,l,z0,b0=vec
                    err=float(np.max(np.abs((a0-b0)-H[i]@E[:,j])))
                    maxerr=max(maxerr,err)
                    assert e not in ids and err<1e-9
                    np.testing.assert_allclose(b0,H[i]@G[:,j],rtol=0,atol=1e-9)
                    fluct=np.sum(E[:,j]**2)*np.sum(H[i]**2)/(len(ids)-1)
                    item=dict(fit=tag,t=t,e=e,event=j,role='grasp'if j%2==0 else 'place',offset_mm2=1.e6*float((a0-b0)@(a0-b0)),permuted_mm2=1.e6*fluct,perp_mm=1.e3*np.linalg.norm(b0-l))
                    for label,target in [('wrist',y),('site',real)]:
                        p=target-mm['mean'][j]
                        distances=1.e6*np.sum((vec-p)**2,axis=1)
                        for arm,val0 in zip('ALCB',distances):item[label+'_'+arm]=val0
                        item[label+'_cross']=2.e6*float((a0-b0)@(b0-p))
                        np.testing.assert_allclose(distances[0]-distances[3],item['offset_mm2']+item[label+'_cross'],rtol=0,atol=1e-7)
                        item[label+'_line']=1.e6*float(np.sum(p**2)-np.square(a0@p)/(a0@a0))if a0@a0>1e-24 else 1.e6*p[1]**2
                    rows0.append(item)
    table('validation_geometry.csv',rows0)
    assert len(rows0)==504
    for label in 'fuv':
        for role in ['grasp','place']:
            group=[r for r in rows0 if r['fit']==label and r['role']==role]
            ids=sorted({(r['t'],r['e'])for r in group})
            assert len(group)==84 and len(ids)==42
            rng=np.random.default_rng(15122655)
            samples=np.column_stack([rng.choice([i for i,(task,e)in enumerate(ids)if task==t],size=(20000,sum(task==t for task,e in ids)))for t in T])
            vals={k:np.array([np.mean([r[k]for r in group if r['e']==e])for t,e in ids])for k in list(group[0])[5:]}
            for target in ('wrist','site'):
                z={a:vals[target+'_'+a]for a in ['A','L','C','B','line']}
                row=dict(fit=label,role=role,target=target,n=len(ids),**{k:np.sqrt(v.mean())for k,v in z.items()})
                for a in ['A','L','C','line']:
                    diff=z[a]-z['B'];low,high=np.quantile(diff[samples].mean(1),[.025,.975])
                    row[a+'_minus_B']=float(diff.mean());row[a+'_lo']=low;row[a+'_hi']=high
                row.update(energy=vals['offset_mm2'].mean(),cross=vals[target+'_cross'].mean(),permutation=vals['permuted_mm2'].mean(),perp=vals['perp_mm'].mean())
                controls.append(row)
                if label=='f':print(role,target,*[round(float(row[k]),3)for k in ['A','L','C','B','line','A_minus_B','A_lo','A_hi','energy','cross','permutation']])
    table('geometry_summary.csv',controls)
    files.update(local('validation_geometry.csv','geometry_summary.csv'))
    put('risk.json',dict(files=files,job=job(),max_m=maxerr,records=len(rows0)))
    print('PASS risk',maxerr)
if __name__=='__main__':main()