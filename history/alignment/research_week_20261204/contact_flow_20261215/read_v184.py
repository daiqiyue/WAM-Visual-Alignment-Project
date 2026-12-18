"""Read-only check of the earlier, explicitly authorized v184 paired experiment."""
from joint import *
def main():
    check()
    d=old.W/'alignment/native_kv_alignment_followup'
    qual=read(d/'qualification_verified.json')
    assert qual['both_arms_passed'] and 'exact17-update prefix'in qual['matched_baseline_reuse']
    both=list(qual['results'].values())
    assert len(both)==2 and len({u['initial_fingerprint']for u in both})==1
    assert all(x['retained_new_updates']==16 and x['cold_restore_and_next_update_exact']and x['physical_action_cold_restore_exact']for x in both)
    train=read(d/'training_verified.json')['result']
    final=read(d/'final_state_verified.json')
    assert train['newly_retained_updates_including_qualification']==5000
    assert train['full_optimizer_rng_parameter_restore']and train['physical_action_restore_exact']and final['full_state_sha256_exact']
    assert final['optimizer_step_min']==final['optimizer_step_max']==train['step']==15000
    checkpt=final['checkpoint']['sha256'];assert train['checkpoint']['sha256']==checkpt
    ref=old.W/'alignment/v216_contact_direct/production/GPU_7214347_matched_native'
    baseline=read(ref/'completed.json')
    assert baseline['original_clean_only']and baseline['new_updates']==5000
    ctrl=baseline['point']['receipt']['sha256']
    assert ctrl==read(d/'plan.json')['arms']['matched_native']['existing_endpoint']['receipt']['sha256']
    def records(p):return [json.loads(v)for v in Path(p).read_text().splitlines()]
    files=[Path(p)for p in read(d/'all5000_updates_observed.json')['original_update_records']]
    o=records(ref/'updates.jsonl');n=sum([records(p)for p in files],[])
    q=records(qual['results']['matched_native']['updates_path'])
    assert len(q)==16 and all(all(x[k]==y[k]for k in ['action','video','step','key'])for x,y in zip(q,o))
    assert [z['step']for z in o]==[z['step']for z in n]==list(range(10001,15001))
    assert [z['key']for z in o]==[z['key']for z in n]
    windows=len({z['key']for z in n})
    episodes=len({z['key'].split(':')[0]for z in n})
    print('keys',len(n),episodes,windows)
    source1=old.W/'alignment/v216_contact_direct/production.py'
    source2=old.W/'alignment/v168_clean_object_motion_alignment/qualify.py'
    assert 'weight = plan["weight"] if arm=="bilateral_contact" else 0.'in source1.read_text()
    assert 'if weight:(weight*aux).backward()' in source2.read_text() and 'with torch.set_grad_enabled(bool(weight))'in source2.read_text()
    assert qual['results']['matched_native']['old_native_prefix_exact']
    assert all((z['auxiliary']is not None)==(z['step']%4==0)and z['gradient']is None for z in o)
    assert all(np.isfinite(z['auxiliary'])and z['weight']==.001 for z in n)
    assert windows==4880 and episodes==308
    updates=[dict(step=x['step'],window=x['key'],base_action=x['action'],candidate_action=y['action'],base_video=x['video'],candidate_video=y['video'],alignment=y['auxiliary'])for x,y in zip(o,n)]
    t=rows(d/'development/paired_rollouts.csv')
    keys0=['contact_native_15k','joint_current_kv']
    groups=defaultdict(dict)
    for r in t:
        a=r['arm'];i=keys0.index(a)
        assert r['checkpoint_sha256']==[ctrl,checkpt][i]
        key=(r['category'],r['case_id'],int(r['task_index']),r['protocol_sha256'])
        assert a not in groups[key]
        groups[key][a]=int(r['success'])
    assert len(t)==280 and len(groups)==len({k[1]for k in groups})==140 and all(len(v)==2 for v in groups.values())
    pairs=[dict(category=k[0],case=k[1],task=k[2],base=v[keys0[0]],aligned=v[keys0[1]],delta=v[keys0[1]]-v[keys0[0]])for k,v in groups.items()]
    report=[]
    for v in ['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']:
        r=[p for p in pairs if (p['category']!='Clean'if v=='OOD'else p['category']==v)]
        report.append(dict(view=v,n=len(r),base=sum(x['base']for x in r),aligned=sum(x['aligned']for x in r),wins=sum(x['delta']>0 for x in r),losses=sum(x['delta']<0 for x in r)))
    summary=read(d/'development/summary.json')['metrics']
    for r in [report[0],report[-1]]:
        v=summary[r['view']]
        assert list(map(lambda h:v['successes'][h],keys0))==[r['base'],r['aligned']]
        assert all(sorted(v[label])==sorted(p['case']for p in pairs if p['delta']==sign and (p['category']=='Clean')==(r['view']=='Clean'))for label,sign in [('wins',1),('losses',-1)])
    src=files+[source1,source2,ref/'updates.jsonl',ref/'completed.json',Path(qual['results']['matched_native']['updates_path']),*map(lambda k:d/k,['plan.json','qualification_verified.json','training_verified.json','final_state_verified.json','development/paired_rollouts.csv','development/summary.json','all5000_updates_observed.json'])]
    table('v184_updates.csv',updates)
    table('v184_pairs.csv',pairs)
    table('v184_counts.csv',report)
    put('v184_verified.json',dict(job=job(),scope='Read-only reconstruction from retained update and rollout logs. Archived control endpoint. No new training or evaluation.',same_start=both[0]['initial_fingerprint'],optimizer_step=15000,control_logged_only_contact_diagnostics=1250,control_aux_weight=0,candidate_aux_weight=0.001,ordered_updates=len(o),unique_episodes=episodes,unique_windows=windows,matched_cases=len(pairs),files=keys([*src,'v184_updates.csv','v184_pairs.csv','v184_counts.csv',Path(__file__).name])))
    print('PASS old v184 paired study',report)
if __name__=='__main__':main()