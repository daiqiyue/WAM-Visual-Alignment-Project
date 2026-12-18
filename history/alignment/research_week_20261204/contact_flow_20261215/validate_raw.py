from joint import *
from grasp_field import *
def main():
    check()
    c=confirm('calibration.json');tr=old.npget('clean_outputs.npz');cam=old.read('camera.json')
    rows0=[];files=[F/n for n in ['protocol.md','calibration.json','grasp_field.py','validate_raw.py']]+[Z/'clean_outputs.npz']
    plan=old.W/'alignment/v318_original_grasp_events/plan.json'
    specs=read(plan)['tasks'];files.extend([plan,Z/'stage.py',Z/'grasp_targets_20261215/clean.py'])
    from stage import cut
    for t in T:
        base=Z/'grasp_targets_20261215'
        f=base/f'val{t}.npz';assert sha(f)==read(base/f'val{t}.json')['hash'];files.extend([f,base/f'val{t}.json'])
        z=npget(f)
        for j,e in enumerate(cam[str(t)]['val']):
            assert e not in cam[str(t)]['train']
            sites=tr[f't{t}_pred'][j]
            m,v,w=params(c,t,sites)
            np.testing.assert_allclose(v[0],sites[0,::2],atol=1e-12)
            np.testing.assert_allclose(v[3],sites[1,::2],atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(v[2]-m[:,:2],axis=1),np.linalg.norm(v[3]-m[:,:2],axis=1),atol=1e-12)
            k=f'e{e}_';p=z[k+'pose']
            src=next(r for r in specs[str(t)]['records']if r['episode']==e)
            path=old.W/src['source_input'];assert sha(path)==src['source_input_sha256']
            assert src['split']=='validation' and read(base/f'val{t}.json')['src']==sha(plan)
            files.append(path)
            with np.load(path)as f:
                ix=f['raw_frames'];act=f['expert_actions']
                np.testing.assert_array_equal(ix,np.arange(len(p)+1))
                u=act[1:]
            np.testing.assert_array_equal(cut(p,u)[0],z[k+'ix'])
            for i,n in enumerate(z[k+'ix'][::2]):
                b=n-8;assert b>=0 and u[n,6]>0
                for d,shift in enumerate([[0.,0.],[.02,0.],[-.02,0.],[0.,.02],[0.,-.02]]):
                    pose=p[b,:3].astype(float).copy();pose[:2]+=shift
                    for arm,pt in zip(ARMS,v):
                        dx,rec=guide(pose,u[:b],u[b:n,:3],m,pt,w)
                        h=np.cumsum(w)[::-1];xy=rec['forecast'][:2];fixed=xy+h@dx
                        ctrl=u[b:n,:3].copy().astype(float);ctrl[:,:2]+=dx
                        xyz=guide(pose,u[:b],ctrl,m,pt,w)[1]['forecast']
                        np.testing.assert_allclose(xyz[:2],fixed,rtol=0,atol=1e-12)
                        assert np.max(np.linalg.norm(dx,axis=1))<.1200001
                        def err(q):return np.linalg.norm(q-p[n,:2])*1000.
                        rows0.append(dict(t=t,episode=e,site=i,shift=d,arm=arm,correct=int(i==rec['slot']),gate=rec['strength'],baseline=err(xy),guided=err(fixed),to_prediction=1000*np.linalg.norm(fixed-pt[i]),zerr=1000*abs(xyz[2]-p[n,2])))
    assert len(rows0)==42*2*5*4
    table('validation.csv',rows0);summary=[]
    for s in (False,True):
        for arm in ARMS:
            z=[r for r in rows0 if r['arm']==arm and bool(r['shift'])==s]
            q=dict(drift=int(s),arm=arm,n=len(z),**{k:float(np.mean([r[k]for r in z]))for k in ['correct','gate','baseline','guided','to_prediction','zerr']})
            summary.append(q);print(q)
    table('diagnostic.csv',summary)
    ok=summary[0]['correct']>=.75 and summary[-1]['guided']<summary[-1]['baseline']
    put('validation.json',dict(job=job(),files=keys(files+['validation.csv','diagnostic.csv']),passed=ok))
    print('PASS analysis, gate',ok)
if __name__=='__main__':main()