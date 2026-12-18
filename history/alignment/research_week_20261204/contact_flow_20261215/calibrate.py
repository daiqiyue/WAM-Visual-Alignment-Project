from joint import *
def main():
    check()
    valid(read(P0/'model.json'));valid(read('lag_frozen.json'));valid(read('panel.json'))
    config=read(D/'native_panel/slot_0.json')
    assert config['checkpoint']['sha256']==CK
    arm=old.npget('actions.npz');cam=old.read('camera.json')
    assert sorted(e for m in cam.values()for e in m['train'])==read('lag_frozen.json')['train']
    files=[P0/'model.json',G/'lag_frozen.json',G/'panel.json',G/'named_sites.json',D/'native_panel/slot_0.json',Z/'actions.npz',Z/'weights.npz',Z/'camera.json',F/'joint.py',F/'run.sbatch',F/'calibrate.py']
    out={};lines=[]
    for t in T:
        ids=cam[str(t)]['train']
        p=np.array([arm[f'e{i}_pose'][arm[f'e{i}_ix'],:3]for i in ids])
        print(t,'positions mm',np.round(1e3*p.mean(0),1).tolist(),'std',np.round(1e3*p.std(0),1).tolist())
        disp=[]
        for e in ids:
            a=arm[f'e{e}_pose'];u=arm[f'e{e}_cmd'];ix=arm[f'e{e}_ix']
            disp.append([a[np.maximum(0,ix-j),:3]-a[ix,:3]for j in [8,16,24]])
        print('lead',np.round(1e3*np.mean(np.linalg.norm(np.asarray(disp),axis=-1),axis=0)).astype(int).tolist())
        out[str(t)]=dict(n=len(ids),xyz=p.mean(0),sd=p.std(0))
    reg=read('named_sites.json')['cases'];cs=read('panel.json')['cases']
    for i,r in enumerate(cs):
        c=r['case_id'];h,s,u,z=tape(r)
        assert r['seed']==7 and r['train_id']==reg[c]['train']
        lines.append(dict(case=c,t=r['train_id'],view=r['category'],state=digest(s),actions=digest(u),success=int(h['success']),steps=len(u)))
    assert len(lines)==72
    table('original.csv',lines)
    put('calibration.json',dict(job=job(),params=out,w=read('lag_frozen.json')['w'],files=keys(files+['original.csv'])))
    print('PASS',T)
if __name__=='__main__':main()