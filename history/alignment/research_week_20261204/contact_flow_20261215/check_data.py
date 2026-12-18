from joint import *
def main():
    check()
    src=old.J/'reach_timing_20261215'
    prev=read(src/'input.json')
    v=npget(src/'clean.npz')
    assert sha(src/'clean.npz')==prev['files'][str(src/'clean.npz')]
    cam=old.read('camera.json')
    plan=old.read(old.W/'alignment/v318_original_grasp_events/plan.json')
    for t in T:
        g=npget(Z/'grasp_targets_20261215'/f'val{t}.npz')
        for e in cam[str(t)]['val']:
            k=f'e{e}_';a=g[k+'pose'];p=v[k+'p'];u=v[k+'u'];ix=g[k+'ix']
            expected=[int(np.argmin(np.linalg.norm(p[:,:3]-a[i,:3],axis=1)))for i in ix]
            pairs=[np.min(np.linalg.norm(p[:,:3]-a[i,:3],axis=1))*1000 for i in ix]
            q=next(x for x in plan['tasks'][str(t)]['records']if x['episode']==e)
            with np.load(old.W/q['source_input'])as f:
                if e==cam[str(t)]['val'][0]:print(t,f.files[:12],len(f['raw_frames']),f['raw_frames'][:8],q['source_input'])
            print(e,len(a),len(p),ix,expected,np.round(pairs,2),np.flatnonzero(np.diff(u[:,6]))+1)
if __name__=='__main__':main()