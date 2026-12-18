from tools0 import *
import pyarrow.parquet as pq
def main():
    check()
    assert key('response.zip')==out('receipt.json')['archive']=='a6a4ac145cd60cc9b068e9547b76f0141ee55158fd798fac331102627ca78ba2'
    valid(out('statistics.json'));valid(out('physics.json'))
    for k in ('fitted.json','inputs.json','sealed.json'):
        for path,h0 in old.read(k)['hashes'].items():assert old.sha(path)==h0
    root=old.W;split=root/'dataset_split_v3.json';all0=read(split)
    a=old.read('camera.json');tr=old.npget('actions.npz');va=old.npget('val_images.npz')
    clean=old.npget('clean_outputs.npz');ds=read(root/'alignment/v493_pregrasp_coverage/verified.json')['clean_data']
    prev={r['episode']:r for v in ds.values()for r in v}
    records=[];stuff={};files=[split,Z/'camera.json',Z/'weights.npz',Z/'clean_outputs.npz',Z/'actions.npz',Z/'val_images.npz',R/'receipt.json',R/'verified.json',*current()]
    for r in all0['episodes']:
        t=r['task_index'];e=r['episode_index'];s=r['split']
        if t not in T:continue
        training=s=='train'
        assert training or s=='validation'
        j=a[str(t)]['train'if training else 'val'].index(e)
        f=root/'phase1/assets'/all0['repo_id']/'data/chunk-000'/f'episode_{e:06d}.parquet'
        assert sha(f)==prev[e]['sha256'];files.append(f)
        z=pq.read_table(f,columns=['observation.state','action','frame_index'],use_threads=False)
        u=np.array(z['action'].to_pylist());p=np.array(z['observation.state'].to_pylist())
        assert len(u)==len(p)==r['length']and u.shape[1]==7 and p.shape[1]==8
        assert np.isfinite(u).all()and np.isfinite(p).all()and np.isin(u[:,6],[0,1]).all()
        np.testing.assert_array_equal(z['frame_index'].to_numpy(),np.arange(len(u)))
        u[:,6]=1.-2.*u[:,6];k=f'e{e}_'
        cl=int(np.flatnonzero(u[:,6]>0)[0])
        assert cl>=1
        ref=(tr if training else va)[k+'init']
        sites=clean[f't{t}_'+('train'if training else 'pred')][j]
        assert sites.shape==(2,4,2)
        align=np.linalg.norm(ref[:3]-p[0,:3])*1000
        if training:
            raw=tr[k+'cmd']
            d=np.linalg.norm(raw[:,:6]-u[0,:6],axis=1)
            match=d.min()
        else:match=''
        records.append(dict(e=e,t=t,split=s,n=len(p),close=cl,packet=cl//8,first_mm=align,raw_match=match))
        for n,v in [('u',u),('p',p),('sites',sites)]:stuff[k+n]=v
    assert len(records)==len({r['e']for r in records})==228 and sum(r['split']=='train'for r in records)==186
    a0=[r for r in records if r['split']=='train']
    for t in T:
        b=[r for r in a0 if r['t']==t]
        print('train',t,len(b),'close',np.percentile([r['close']for r in b],[0,25,50,75,100]),'init mm',np.percentile([r['first_mm']for r in b],[50,100]),'max',max(r['raw_match']for r in b))
    table('demonstrations.csv',records);npz(F/'clean.npz',**stuff)
    files.extend([F/'demonstrations.csv',F/'clean.npz'])
    put('input.json',dict(job=job(),files=take(files),clean=228))
    print('PASS 186 + 42')
if __name__=='__main__':main()