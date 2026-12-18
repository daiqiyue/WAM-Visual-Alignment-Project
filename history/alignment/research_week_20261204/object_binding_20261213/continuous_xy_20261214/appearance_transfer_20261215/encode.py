from study import *
import numpy as np
archive=archive('features')
def lock():
    return hashes([D/n for n in ('encode.py','encode.sbatch','pixel_lock.json','protocol.md','study.py','cases.json')]+[NR/'fresh_receipt.json',J/'grasp_offset_transfer/visual_fit.py',W/'alignment/v315_raw_camera_probe_recovery/extract.py'])
def main():
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision
    import torch
    assert os.environ['SLURM_JOB_ID'] and os.environ['CUDA_VISIBLE_DEVICES']and 'H100'in torch.cuda.get_device_name()
    assert lock()==read('encoder_lock.json')
    assert all(sha(k)==h for k,h in read(NR/'inputs.json')['hashes'].items() if 'dinov2-with-registers-base/' in k)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    model=Vision()
    with zipfile.ZipFile(Z.with_name('joint_location_private.zip'))as z:
        name='panel/s914121400.npz';raw=z.read(name)
        assert hashlib.sha256(raw).hexdigest()==load(NR/'fresh_receipt.json')['inputs'][name]
        with np.load(io.BytesIO(raw))as p:
            delta=float(np.abs(model.grid(p['rgb'])-p['grid']).max())
            print('max reference error',delta,flush=True);assert delta<1e-4
    files=[frames(t)for t in T]
    names=set();out=[];states=set();max_repeat=0.;cases=read('cases.json')['cases']
    ids={str(x['seed'])+'.npz':x['t']for x in cases}
    for path in files:
        with zipfile.ZipFile(path)as z:
            for k in z.namelist():
                with np.load(io.BytesIO(z.read(k)))as h:
                    key=str(h['initial'][0])
                    assert key not in states;states.add(key)
                    max_repeat=max(max_repeat,float(h['repeat'].max()))
                    assert max_repeat<1.5 and (h['delta'][:,0]>0).all() and h['delta'][2,1]==0.
                    assert names.isdisjoint(h['image'].tolist())and len(set(h['image'].tolist()))==4
                    names.update(h['image'].tolist())
                    assert str(h['contract'])==sha(D/'pixel_lock.json') and ids.pop(k)==int(h['t'])and k==str(h['seed'])+'.npz'
                    x=h['rgb'];assert x.shape==(4,2,128,128,3) and np.array_equal(x[3,1],x[0,1])
                    assert [hashlib.sha256(v.tobytes()).hexdigest()for v in x]==h['image'].tolist()
                    g=np.stack([model.grid(v)for v in x])
                    if int(h['seed'])%1000==0:
                        for v,q in zip(x,g):np.testing.assert_array_equal(model.grid(v),q)
                    assert np.isfinite(g).all()and g.shape==(4,2,14,14,32)
                    a=io.BytesIO();np.savez_compressed(a,grid=g,image=h['image'],contract=sha(D/'encoder_lock.json'))
                    out.append(('features/'+k,a.getvalue()))
                    if len(out)%48==0:print('validated',len(out),flush=True)
    assert not ids and len(out)==6*N and len(states)==6*N and len(names)==24*N
    with zipfile.ZipFile(archive,'a')as z:
        assert not z.testzip()
        for key,v in out:
            if key in z.namelist():assert z.read(key)==v
            else:z.writestr(key,v)
    m={k:hashlib.sha256(v).hexdigest()for k,v in out}
    with zipfile.ZipFile(archive)as z:assert all(hashlib.sha256(z.read(k)).hexdigest()==m[k]for k in m)
    save('feature_map.json',dict(job=os.environ['SLURM_JOB_ID'],reference=delta,repeat=max_repeat,states=len(states),images=len(names),files=hashes(files),grids=m,lock=sha(D/'encoder_lock.json')))
    print('Saved',len(out),sha(D/'feature_map.json'))
if __name__=='__main__':
    if len(sys.argv)>1:save('encoder_lock.json',lock())
    else:main()
