from joint import *
from grasp_field import *
def main():
    check()
    c=confirm('calibration.json');tr=old.npget('clean_outputs.npz');cam=old.read('camera.json')
    rows0=[];files=[F/n for n in ['protocol.md','calibration.json','grasp_field.py','validate_indexed.py']]+[Z/'clean_outputs.npz']
    plan=old.W/'alignment/v318_original_grasp_events/plan.json'
    specs=read(plan)['tasks'];files.extend([plan,Z/'stage.py',Z/'grasp_targets_20261215/clean.py'])
    from stage import cut
    entries=[]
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
                assert np.all(np.diff(ix)>0) and ix.max()<=len(p) and ix.min()>=0
                full=np.full((len(p)+1,7),np.nan)
                full[ix]=act
                u=full[1:]
            stamps=z[k+'ix']
            req=np.unique(np.concatenate([np.arange(max(0,n-15),n+1)for n in stamps[::2]]))
            missing=req[~np.isfinite(u[req]).all(1)]
            if len(missing):
                print('unavailable action stamps',t,e,missing,flush=True)
                from v150_clean_demo_physics.range_h5 import RangeFile
                import h5py
                with RangeFile(specs[str(t)]['url'],byte_limit=128*1024**2)as h,h5py.File(h,'r')as rawdb:
                    demo=rawdb['data'][src['raw_demo']]
                    complete=demo['actions'][:]
                    np.testing.assert_array_equal(complete[ix],act)
                    np.testing.assert_array_equal(demo['obs/ee_states'][:len(p)],p)
                    u=complete[1:]
                    np.testing.assert_array_equal(cut(p,u)[0],stamps)
                    npz(F/f'missing_{e}.npz',index=missing,actions=u[missing])
                    files.append(F/f'missing_{e}.npz')
            assert np.isfinite(u[req]).all()
            entries.append(dict(episode=e,holes=len(p)+1-len(ix),needed=len(missing),used=digest(u[req])))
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
    assert len(entries)==42
    table('frame_map.csv',entries)
    files.append(F/'frame_map.csv')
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