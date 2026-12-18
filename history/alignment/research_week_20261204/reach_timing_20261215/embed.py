from tools0 import *
def main():
    torch=gpu()
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision
    from predict import model,output,feature
    lock=get0('cohort.json')
    for f in ('embed.py','cohort.npz','images.sbatch'):assert code(f)==lock['files'][str(F/f)]
    hashes={k:v for k,v in old.read(L.parent/'joint_location/inputs.json')['hashes'].items()if 'dinov2-with-registers-base/'in k}
    assert hashes and all(old.sha(k)==s for k,s in hashes.items())
    w=old.npget('weights.npz');ca=old.read('camera.json')
    vision=Vision()
    with zipfile.ZipFile(old.Y/'xy_frames0.zip')as z:
        with np.load(io.BytesIO(z.read('1215040000.npz')))as p:ref=p['rgb'][0]
    mx=float(abs(vision.grid(ref)-old.npget('obs.npz')['t0'][0]).max());assert mx<1.e-4
    data=ar0('cohort.npz');stats={};grids={}
    for i,r in enumerate(lock['cases']):
        c=r['case'];t=r['task']
        a,b=data[c+'_rgb'];p=data[c+'_p'][0].astype(np.float32)
        assert [digest(x)for x in (a,b,p)]==[r['image'],r['wrist'],r['proprio']]
        g=vision.grid([a,b]);m=model(t,w);x=feature(g,p,ca[str(t)]['camera'],m['sites']);y=output(m,x[None])[0]
        assert y.shape==(2,4,2)and np.isfinite(y).all()
        stats[c]=dict(sites=y,grid=digest(g));grids[c]=g
        if not i%16:print('encoded',i)
    npz(F/'grid.npz',**grids)
    put('sites.json',dict(job=job(),cases=stats,files=take([F/'cohort.json',F/'grid.npz',F/'embed.py']),parity=mx,peak=int(torch.cuda.max_memory_allocated()),weights=hashes))
    print('PASS vision',len(stats),mx)
if __name__=='__main__':main()