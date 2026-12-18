from tools0 import *
def main():
    check();guard();verify('route_result.json')
    assert code('route_lock.json')=='0e16a3b6377553fbd20874cf1bd35fc64c0d5f9dc1eb57a0a2894e227464db19'
    assert code('frozen.json')=='efa7bbb043c50e6c82a3662b125a660786be8ab2dccd138238b5a191695155c3'
    folder=old.W/'alignment'
    src=folder/'v184_query_free_wrist_policy/development/summary.json'
    ref=folder/'v425_clean_trajectory_switch/verified_140.json'
    diag=folder/'v496_early_approach_envelope/verified.json'
    selected={z['task']:int(z['train'])for z in rows('mapping.csv')}
    m=verify('route_lock.json');r0={r['case']:r for r in read(ref)['rows']};hist=read(diag)
    out0=[r for r in read(src)['rows'] if r['arm']=='query_free_wrist_alignment'and r['task']in selected]
    print('eligible',len(out0),Counter(r['category']for r in out0))
    assert len(out0)==84
    files=[F/k for k in ['archive_protocol.md','cohort.py','embed.py','images.sbatch','route_lock.json','frozen.json','second.py','route.py','detector.py']]+[src,ref,diag,G/'mapping.csv']
    entries=[];data={}
    previous={r['initial']for r in csv0('native_episodes.csv')}
    for i,r in enumerate(out0):
        c=r['case_id'];t=selected[r['task']]
        assert r['checkpoint_sha256']==CK and r['category']in [*CATS,'Sensor Noise']
        f=Path(r['metadata']);assert sha(f)==r['metadata_sha256']
        d=f.parent
        state=d/'initial_sim_state.npy';input0=d/'first_input.json';pix=d/'first_current_before_guard.npz'
        tag=d/'canonical_start_guard.json';assert read(tag)['passed']
        s=np.load(state,allow_pickle=False)
        assert digest(s)not in previous
        ids=read(input0)
        with np.load(pix,allow_pickle=False)as p:
            a,b,o=[p[k] for k in ['image','wrist_image','proprio']]
            for k,v in zip(['image','wrist','proprio'],[a,b,o]):assert digest(v)==ids[k+'_sha256'],(c,k)
            assert a.shape==b.shape==(256,256,3) and o.shape==(8,)
        g=r0[c];tr=Path(g['metadata']).parent/'trajectory_route.jsonl'
        assert sha(tr)==g['trace_sha256']
        u0=d/'actions.npy';u1=tr.with_name('actions.npy')
        assert sha(u0)==r['executed_action_array_sha256']==hist['sources'][str(u0)]
        u=np.load(u0,allow_pickle=False);alt=np.load(u1,allow_pickle=False)
        n=len(u)if g['switch_step']is None else int(g['switch_step'])
        np.testing.assert_array_equal(u[:n],alt[:n])
        h=m['tasks'][str(t)]['horizon']
        steps=[0]
        for k in range(0,min(h+1,len(u)-7),8):
            if np.any(u[k:k+8,6]>0):break
            if k:steps.append(k)
        assert max(steps)<=n,(c,n,max(steps))
        path=[json.loads(v)for v in tr.read_text().splitlines()][:len(steps)]
        assert [r0['step']for r0 in path]==steps
        p=np.array([j['proprio']for j in path])
        np.testing.assert_array_equal(o,p[0])
        assert r['steps']==len(u)and r['success']==hist['rows'][c]['native_success']
        entries.append(dict(case=c,task=t,plus=r['task_index'],init=r['init_state_id'],group=r['category'],initial=digest(s),original=str(f),cmd=digest(u),prefix=n,last=steps[-1],image=digest(a),wrist=digest(b),proprio=digest(o)))
        data[c+'_p']=p;data[c+'_u']=u;data[c+'_rgb']=np.stack([a,b])
        files.extend([state,pix,input0,u0,u1,tag,tr,f])
        if not i%12:print('verified cohort',i,c)
    n=Counter(r['initial']for r in entries)
    print('starts',len(n),Counter(n.values()))
    assert len(n)==12 and set(n.values())=={7}
    for d0 in n:
        assert Counter(r['group']for r in entries if r['initial']==d0)==dict(zip([*CATS,'Sensor Noise'],[1,2,2,2]))
    npz(F/'cohort.npz',**data)
    put('cohort.json',dict(cases=entries,files=take([*files,F/'cohort.npz']),job=job(),source=str(src),old=str(diag)))
    print('PASS separate native roster',len(entries))
if __name__=='__main__':main()