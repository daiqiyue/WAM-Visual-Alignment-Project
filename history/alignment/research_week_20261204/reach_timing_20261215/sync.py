from tools0 import *
def main():
    check();q=verify('input.json')
    x=ar0('clean.npz');ys=old.npget('actions.npz')
    path=old.W/'alignment/v318_original_grasp_events/plan.json'
    y={s['episode']:s for z in read(path)['tasks'].values()for s in z['records']}
    vals=[]
    for row in csv0('demonstrations.csv'):
        e=int(row['e']);r=y[e];k=f'e{e}_'
        assert r['split']==row['split'] and q['files'][str(old.W/r['original_parquet'])]==r['parquet_sha256']
        f=old.W/r['source_input'];assert sha(f)==r['source_input_sha256']
        with np.load(f,allow_pickle=False)as z:
            h=z['raw_frames'];u=z['expert_actions'];v=x[k+'u'];p=x[k+'p']
            assert np.all(h[1:]>h[:-1])and len(h)==len(u)==len(v)
            np.testing.assert_allclose(v,u,atol=1.e-6,rtol=0)
            np.testing.assert_array_equal(v[:,6],u[:,6])
            rec=dict(e=e,t=row['t'],split=r['split'],first=int(h[0]),max_abs=float(abs(v-u).max()),mean_mm='',shift_mm='',next_mm='')
            if row['split']=='train':
                j=(h>0)&(h<len(ys[k+'cmd']))
                i=h[j];ref=ys[k+'pose']
                np.testing.assert_array_equal(ys[k+'cmd'][i-1],u[j])
                mm=lambda d:np.mean(np.linalg.norm(ref[i+d,:3]-p[j,:3],axis=1))*1000
                rec.update(mean_mm=mm(-1),shift_mm=mm(0),next_mm=mm(1)if i[-1]+1<len(ref)else'')
            vals.append(rec)
    print('first raw',Counter(v['first']for v in vals),'max abs',max(v['max_abs']for v in vals))
    for f in ['mean_mm','shift_mm','next_mm']:
        v=[a[f]for a in vals if a[f]!=''];print(f,len(v),np.mean(v)if v else None)
    table('sync.csv',vals)
    put('sync.json',dict(job=job(),files=take([F/'input.json',F/'sync.py',F/'sync.csv',path]),matched=len(vals)))
    print('PASS dataset linkage')
if __name__=='__main__':main()