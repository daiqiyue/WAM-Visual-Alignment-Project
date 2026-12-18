"""Read task predicates from recorded action sequences for all changed outcomes in the first 40 Plus cases."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ALIGN = HERE.parents[1]
ROOT = ALIGN.parent
STUDY = ALIGN/'teacher_mean_alignment'
VENDOR = ROOT/'phase1/vendor/LIBERO'
BASE_TASK = VENDOR/'libero/libero'
def read(path):
    return json.loads(Path(path).read_bytes())
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2)

def freeze():
    prefix=HERE.parent/'verified_development/60_0_0.json'
    snapshot=read(prefix)
    assert all(sha(k)==v for k,v in snapshot['sources'].items())
    metric=snapshot['comparisons']['mean_none_vs_parent']['metrics']['OOD']
    assert metric['n']==40
    dev=STUDY/'evaluations/mean_none/development'
    latest=[r for n in (1,2) for r in read(dev/f'verified_shard{n}.json')['rows']]
    parent_path=ALIGN/'v184_query_free_wrist_policy/development/summary.json'
    parent={r['case_id']:r for r in read(parent_path)['rows'] if r['arm']=='query_free_wrist_alignment'}
    manifest=read(HERE.parent/'research_manifest.json')['existing_fixed_experiment']
    protocol_path=ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json'
    protocol=read(protocol_path)
    assert manifest['locked_development_protocol']==protocol['identity_sha256']
    assert [r['case_id'] for r in latest]==[r['case_id'] for r in protocol['cases'][20:60]]
    labels=ALIGN/'v243_target_approach/plan.json'
    reuse_src=ALIGN/'v291_refresh_failure_physics/verified.json'
    reuse={r['case_id']:r['events']['native'] for r in read(reuse_src)['rows']}
    sources={prefix,parent_path,protocol_path,labels,reuse_src,Path(__file__),HERE/'CPU.sbatch',
             ALIGN/'v291_refresh_failure_physics/replay.py',ALIGN/'v149_background_contact_replay/replay.py'}
    cases={}
    for new,c in zip(latest,protocol['cases'][20:60],strict=True):
        cid=c['case_id']
        old=parent[cid]
        assert all(old[k]==new[k] for k in ('suite','task_index','perturbation','init_state_id','policy_seed','protocol_sha256'))
        assert old['checkpoint_sha256']==manifest['common_initialization']['receipt']['sha256']
        if old['success']==new['success']:continue
        item={}
        for name,row in [('parent',old),('mean_none',new)]:
            meta=Path(row['metadata'])
            base=meta.parent
            assert sha(meta)==row['metadata_sha256'] and sha(base/'actions.npy')==row['executed_action_array_sha256']
            assert read(meta)['case_id']==cid and sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
            sources.update(base/f for f in ('actions.npy','metadata.json','raw_initial_state_guard.json','canonical_start_guard.json','initial_sim_state.npy'))
            rec=dict(path=str(base),steps=row['steps'],success=bool(row['success']),actions=row['executed_action_array_sha256'])
            prev=reuse.get(cid)
            if prev and prev['command_sha256']==rec['actions'] and prev['steps']==rec['steps']:
                assert sha(prev['trace'])==prev['sha256'] and prev['same_recorded_outcome'] and prev['initial_sim_max_delta']<1e-10
                rec['reuse']=prev
                sources.add(Path(prev['trace']))
            item[name]=rec
        task=c['spec']['base_task_name'];clean=f"clean_t{c['task_index']:02}_i{c['spec']['init_state_id']:02}"
        bddl=BASE_TASK/'bddl_files/libero_10'/f'{task}.bddl'
        initial=BASE_TASK/'init_files/libero_10'/f'{task}.pruned_init'
        sources.update([bddl,initial,Path(c['canonical_start_reference'])])
        entry=dict(case=c,initial=str(initial),bddl=str(bddl),target=read(labels)['cases'][clean]['target'])
        cases[cid]=dict(entry=entry,policies=item)
    assert set(cases)==set(metric['gains']+metric['regressions'])
    save(HERE/'plan.json',dict(cases=cases,protocol=protocol['identity_sha256'],source_sha256={str(p):sha(p) for p in sources},
         selection='Every discordance in the already exposed first 40 fixed Plus cases; post-hoc physical diagnosis. No checkpoint selection.'))
    print('Selected',len(cases),'pairs;',sum('reuse' in r for x in cases.values() for r in x['policies'].values()),'archived traces with identical commands.')

def run():
    import numpy as np
    from simulator_logging import prepare_simulator_logging
    from v291_refresh_failure_physics.replay import artifact,simulate
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    plan=read(HERE/'plan.json')
    assert all(sha(p)==h for p,h in plan['source_sha256'].items())
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    prepare_simulator_logging(out)
    goals=[];bodies=[];traces={}
    for cid,config in plan['cases'].items():
        e=config['entry']
        for name,rec in config['policies'].items():
            proven=artifact(Path(rec['path']),rec['success'],rec['steps'],rec['actions'],e['case'])
            if 'reuse' in rec:
                ev=rec['reuse'];trace=Path(ev['trace'])
            else:
                trace=out/f'{cid}_{name}.json'
                ev=simulate(e,proven,trace)
            samples=read(trace);rows=samples['samples']
            assert len(rows)==rec['steps']+1 and ev['initial_sim_max_delta']<1e-10
            flags=np.asarray([r[-1] for r in rows],dtype=bool)
            assert np.flatnonzero(np.all(flags,axis=1)).tolist()==([rec['steps']] if rec['success'] else [])
            def first(mask):
                hits=np.flatnonzero(mask)
                return int(hits[0]) if len(hits) else None
            for i,goal in enumerate(samples['goals']):
                goals.append(dict(case=cid,policy=name,steps=rec['steps'],success=rec['success'],predicate=' '.join(goal),
                    first_true=first(flags[:,i]),true_steps=int(flags[:,i].sum()),true_at_end=bool(flags[-1,i])))
            closed=np.array([bool(r[0]) for r in rows])
            for i,subject in enumerate(samples['subjects']):
                if not samples['movable'][i]:continue
                contacts=np.array([r[1][i] for r in rows]);xyz=np.asarray([r[2][i] for r in rows])
                sustained=first(np.lib.stride_tricks.sliding_window_view((contacts==3)&closed,3).all(axis=1))
                bodies.append(dict(case=cid,policy=name,subject=subject,first_contact=first(contacts!=0),
                    first_closed_bilateral_three_steps=sustained,max_lift_cm=float((xyz[:,2].max()-xyz[0,2])*100)))
            traces[cid+'/'+name]=dict(file=str(trace),sha256=sha(trace),actions=rec['actions'],initial_max_abs_delta=ev['initial_sim_max_delta'],reused='reuse' in rec)
            print(cid,name,rec['steps'],rec['success'],flags[-1].tolist(),flush=True)
    for name,values in [('predicates',goals),('objects',bodies)]:
        with (out/(name+'.csv')).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=values[0]);writer.writeheader();writer.writerows(values)
    save(out/'completed.json',dict(plan_sha256=sha(HERE/'plan.json'),traces=traces,policy_rollouts_added=0,
         csv_sha256={name:sha(out/name) for name in ('predicates.csv','objects.csv')}))

if __name__=='__main__':
    if sys.argv[1:]==['freeze']:freeze()
    elif sys.argv[1:]==['run']:run()
    else:raise SystemExit('Expected freeze or run')
