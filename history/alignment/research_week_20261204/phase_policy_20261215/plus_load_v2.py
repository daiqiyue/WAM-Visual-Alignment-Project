from mbase import *
from primitive import *
def second(r):
    from v33.common import digest as ident
    from expanded_plus.environment import official_state
    from evaluation_exposure.heldout_candidates import state_rows
    meta=Path(r['original']);folder=meta.parent
    trial=read(folder/'trial_contract.json');spec=trial['spec'];base=spec['base_task_name']
    assert trial['checkpoint_sha256']==CK and trial['case_id']==r['case']
    ref=read(folder/'raw_initial_state_guard.json')
    assert ref['passed']and ref['requested_init_state_id']==r['init']==spec['init_state_id']
    orig=spec.get('name',base)
    if r['group']=='Sensor Noise':
        assert orig.startswith(base+'_view_0_0_100_0_0_initstate_0_noise_')
        name=base
    else:name=orig
    package=old.W/'alignment/vendor/LIBERO-plus/libero/libero'
    b=package/'bddl_files/libero_10'/(name+'.bddl')
    path=Path(ref['source'])
    row=state_rows(path,False)[r['init']]
    y=np.asarray(row.tolist(),dtype=np.float64)
    assert digest(y)==ref['canonical_float64_sha256']
    record=dict(task=base,task_index=r['plus'],case_id=r['case'],seed=spec['policy_seed'],category=r['group'],init_state_id=r['init'],state_file_sha256=sha(path),state_path=str(path),state_row_sha256=ident(row.tolist()),state_width=len(y),raw_float64_sha256=digest(y),bddl=str(b),virtual_bddl=str(b),bddl_sha256=sha(b),original_visual_variant=orig)
    np.testing.assert_array_equal(y,official_state(record))
    assert record['seed']==read(folder/'reset.json')['RNG_seed']
    return record,[folder/k for k in ['trial_contract.json','raw_initial_state_guard.json','reset.json']]
def main():
    check();verify('model.json');assert verify('pilot.json')['proceed']
    from expanded_plus.environment import official_state
    assert sha(D0/'timing.zip')==read(D0/'receipt.json')['archive']
    valid(read('panel.json'));valid(read(D0/'sites.json'))
    first=read('panel.json')['cases'];n1=read('named_sites.json')['cases']
    m=read(D0/'cohort.json');second_sites=read(D0/'sites.json')['cases']
    hist=npget(D0/'cohort.npz')
    nm={int(r['train']):r['task']for r in rows('mapping.csv')}
    q0=ar('primitives.npz')
    inputs=[G/'panel.json',G/'named_sites.json',G/'mapping.csv',E,G/'replay_original.py',D0/'sites.json',D0/'cohort.json',F/Path(__file__).name]
    out=[];yy=[];proof={};orig=[]
    for panel,rs in [(1,first),(2,m['cases'])]:
        for r in rs:
            if panel==1:
                cfg=r;t=r['train_id'];c=r['case_id'];v=n1[c]
                _,s,_,_=tape(r)
                assert v['train']==t
            else:
                cfg,files=second(r);inputs.extend(files)
                c=r['case'];t=r['task'];v=second_sites[c]
                s=np.load(Path(r['original']).parent/'initial_sim_state.npy')
                assert digest(s)==r['initial']
                with np.load(Path(r['original']).parent/'first_current_before_guard.npz',allow_pickle=False)as z:
                    p=z['proprio']
                assert digest(p)==r['proprio']
                np.testing.assert_array_equal(p,hist[c+'_p'][0])
                orig.append((str(p.dtype),str(hist[c+'_p'].dtype)))
            assert nm[t]==cfg['task']
            a=official_state(cfg);assert a.shape==s.shape
            sites=np.array(v['sites']);yy.append(sites)
            off=geometry(sites,q0[f't{t}_mean'])
            if len(out)%24==0:print('source',len(out),Counter(orig),flush=True)
            out.append(dict(id=c,panel=panel,scope='plus',t=t,config=cfg,initial=[digest(s)],view=cfg['category'],offset=off,seed=cfg['seed']))
            proof[c]=digest(s)
    assert len(out)==len(proof)==156
    assert Counter(Counter(proof.values()).values())=={3:24,7:12}
    pack('plus_input.npz',xy=np.stack(yy))
    files=local('model.json','pilot.json','run_phase.py','primitive.py','plus_input.npz','transfer_note.md')
    files.update(take(inputs))
    put('plus_lock.json',dict(cases=out,files=files,job=job(),planned=624,proprio_formats=sorted(Counter(orig).items())))
    print('PASS sealed',len(out),code('plus_lock.json'))
if __name__=='__main__':main()