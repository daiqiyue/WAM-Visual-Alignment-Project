from joint import *
import av,pyarrow.parquet as pq
def main():
    check()
    split=read(old.W/'dataset_split_v3.json')
    base=old.W/'phase1/assets'/split['repo_id']
    meta=old.read('camera.json');rows0=[];samples={};src=[F/'probe_plan.md',F/'probe_data.py',old.W/'dataset_split_v3.json']
    archive=old.J/'reach_timing_20261215'
    q=npget(archive/'clean.npz')
    assert sha(archive/'clean.npz')==read(archive/'input.json')['files'][str(archive/'clean.npz')]
    ref=read(archive/'input.json')['files']
    for ep in split['episodes']:
        t=ep['task_index'];e=ep['episode_index']
        if t not in T or ep['split']!='validation':continue
        assert e in meta[str(t)]['val'] and e not in meta[str(t)]['train']
        pqpath=base/f'data/chunk-000/episode_{e:06d}.parquet'
        assert sha(pqpath)==ref[str(pqpath)]
        src.append(pqpath)
        p=np.array(pq.read_table(pqpath,columns=['observation.state'],use_threads=False)['observation.state'].to_pylist(),np.float32)
        np.testing.assert_array_equal(p,q[f'e{e}_p'].astype(np.float32))
        u=q[f'e{e}_u'];start=int(np.flatnonzero(u[:,6]>0)[0])-8
        assert 0<start<len(p)==len(u)
        for cam in ['image','wrist_image']:
            f=base/f'videos/chunk-000/observation.images.{cam}/episode_{e:06d}.mp4'
            src.append(f)
            with av.open(str(f))as container:
                container.streams.video[0].thread_count=1
                for i,a in enumerate(container.decode(video=0)):
                    if i in [0,start]:
                        rgb=a.to_ndarray(format='rgb24')
                        assert rgb.shape==(256,256,3)and rgb.std()>1
                        samples[f'e{e}_{i}_{cam}']=rgb
                    if i==start:break
                assert i==start
        for i in [0,start]:
            k=f'e{e}_{i}_'
            samples[k+'p']=p[i]
            rows0.append(dict(t=t,e=e,k=i,seed=7+i//8,instruction=ep['instruction'],hashes=[digest(samples[k+n])for n in ('image','wrist_image','p')]))
    assert len(rows0)==84 and len(samples)==252
    npz(F/'probe_input.npz',**samples)
    put('probe_inputs.json',dict(job=job(),frames=rows0,files=keys(src+['probe_input.npz'])))
    print('PASS 42 x two export-frame inputs')
if __name__=='__main__':main()