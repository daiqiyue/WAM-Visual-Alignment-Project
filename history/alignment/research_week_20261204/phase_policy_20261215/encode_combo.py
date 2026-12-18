from mbase import *
def main():
    torch=gpu()
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision
    from predict import feature,output
    from primitive import geometry
    plan=verify('combo_plan.json')
    hashes={k:v for k,v in old.read(L.parent/'joint_location/inputs.json')['hashes'].items()if 'dinov2-with-registers-base/'in k}
    assert hashes and all(old.sha(k)==s for k,s in hashes.items())
    prior=old.read('states.json.gz')+get('trial/states.json')
    ids={r['seed']for r in prior};imgs={z for r in prior for z in r['image']}
    seen={r['initial'][0]for r in prior}|{digest(np.asarray(r['reset']))for r in prior}
    assert len(ids)==1536 and len(imgs)==6144 and len(seen)==3072
    vision=Vision();cam=old.read('camera.json');w=ar('combo_vision.npz')
    with zipfile.ZipFile(old.Y/'xy_frames0.zip')as z:
        with np.load(io.BytesIO(z.read('1215040000.npz')))as p:ref=p['rgb'][0]
    mx=float(abs(vision.grid(ref)-old.npget('obs.npz')['t0'][0]).max());assert mx<1e-4
    items={};index=[];files=local('combo_plan.json',Path(__file__).name,'encode_combo.sbatch')
    for name in ['pilot']+list(map(str,range(6))):
        part='frame_'+name+'.json';meta=verify(part)
        assert meta['contract']==code('combo_plan.json')
        files.update(local(part));x=ar('view_'+name+'.npz')['rgb']
        for r,images in zip(meta['rows'],x):
            sig=r['initial'][0];sh=digest(np.asarray(r['reset']))
            assert r['seed']not in ids and sig not in seen and sh not in seen
            assert r['images']==list(map(digest,images))and imgs.isdisjoint(r['images'])and len(set(r['images']))==2
            seen.update([sig,sh]);ids.add(r['seed']);imgs.update(r['images'])
            g=np.stack([vision.grid(pair)for pair in images])
            if name=='pilot':
                for img,grid in zip(images,g):np.testing.assert_array_equal(grid,vision.grid(img))
            assert g.shape==(2,2,14,14,32)and np.isfinite(g).all()
            items[r['seed']]=(r,g)
        print('encoded',name,len(items),flush=True)
    assert len(items)==384 and len(ids)==1920 and len(imgs)==6912 and len(seen)==3840
    states=[];allgrids=[];xy=[];maes=[]
    for spec in plan['rows']:
        r,g=items[spec['seed']];t=str(r['t']);allgrids.append(g)
        assert all(r[k]==v for k,v in spec.items())
        for view,z in zip(['clean','joint'],g):
            for tag in 'fuv':
                key=tag+t+'_'
                m={k[len(key):]:v for k,v in w.items() if k.startswith(key)}
                h=feature(z,np.array(r['pose']),cam[t]['camera'],m['sites'])
                sites=output(m,h[None])[0]
                offsets=geometry(sites,m['mean'])
                assert np.isfinite(offsets).all()
                c=f"{r['seed']}_{view}_{tag}"
                states.append(dict(r,scope='combo',view=view,fit=tag,id=c,offset=offsets,**plan['templates'][t]))
                xy.append(sites)
    pack('combo_input.npz',xy=np.stack(xy),grids=np.stack(allgrids))
    files.update(local('combo_input.npz','run_combo.py','run_phase.py'))
    put('combo_lock.json',dict(job=job(),encoder=hashes,peak=int(torch.cuda.max_memory_allocated()),parity=mx,cases=states,files=files))
    print('PASS encoder and sites',len(states),code('combo_lock.json'))
if __name__=='__main__':main()