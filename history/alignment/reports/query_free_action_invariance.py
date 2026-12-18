"""Compare executed first action blocks across fixed clean and shifted observations."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .pair_native_10k import NATIVE, ROOT, load, sha


QUERY_FREE=ROOT/'v184_query_free_wrist_policy/development'
SIDES=('native','query_free','correspondence')
LABELS=('Light Conditions','Background Textures','Sensor Noise')


def read_worker(folder,branch,count):
    available=range(1+count//20)
    paths=[folder/branch/f'verified_shard{i}.json' if branch else folder/f'verified_shard{i}.json' for i in available]
    rows=[row for path in paths for row in load(path)['rows']]
    assert len(rows)==len({r['case_id'] for r in rows})==count+20
    return {r['case_id']:r for r in rows},{str(p):sha(p) for p in paths}


def block(raw):
    meta=Path(raw['metadata'])
    actions=meta.with_name('actions.npy')
    assert sha(meta)==raw['metadata_sha256'] and sha(actions)==raw['executed_action_array_sha256']
    evidence=load(meta)
    assert evidence['status']=='completed' and evidence['checkpoint_sha256']==raw['checkpoint_sha256']
    assert evidence['success']==bool(raw['success']) and evidence['reset_and_all_chunk_seeds_verified']
    guard=load(meta.with_name('canonical_start_guard.json'))
    assert guard['passed']
    values=np.load(actions,allow_pickle=False)
    assert len(values)==raw['steps'] and len(values)>=8 and values.shape[1]==7 and np.isfinite(values).all()
    return values[:8].astype(np.float64),guard['actual']


def summarize(rows):
    rows=[row for row in rows if row['category'] in LABELS]
    out={}
    for category in (*LABELS,'All'):
        sample=[r for r in rows if r['category']==category or category=='All']
        tasks=defaultdict(list)
        shortcut=[]
        for row in sample:
            delta=row['sides']['query_free']['translation_rms']-row['sides']['native']['translation_rms']
            tasks[row['task']].append(delta)
            if row['sides']['query_free']['success'] and not row['sides']['native']['success']:
                shortcut.append(delta)
        groups=np.array([(sum(vals),len(vals)) for vals in tasks.values()])
        draw=np.random.default_rng(208).integers(0,len(tasks),size=(10_000,len(tasks)))
        mass=groups[draw].sum(axis=1)
        out[category]=dict(cases=len(sample),
                within_policy_ood_minus_clean_xyz_rms_medians={arm:float(np.median([r['sides'][arm]['translation_rms'] for r in sample])) for arm in SIDES},
                candidate_minus_native_xyz_rms_mean=float(groups[:,0].sum()/groups[:,1].sum()),
                query_free_lower_difference=sum(float(x)<0 for vals in tasks.values() for x in vals),
                task_cluster_95=np.quantile(mass[:,0]/mass[:,1],[.025,.975]).tolist(),
                changed_to_success_count=len(shortcut),
                changed_to_success_with_lower_difference=sum(x<0 for x in shortcut))
    return out


def run(count):
    import json
    from datetime import datetime,timezone

    comparisons={};sources={}
    specs=dict(native=(NATIVE,'matched_native'),query_free=(QUERY_FREE,None),correspondence=(NATIVE,'correspondence'))
    for name,(folder,branch) in specs.items():
        worker,hashes=read_worker(folder,branch,count)
        comparisons[name]=worker
        sources.update(hashes)
    assert comparisons['query_free'].keys()==comparisons['native'].keys()==comparisons['correspondence'].keys()
    fields=('case_id','task_index','category','suite','perturbation','init_state_id','policy_seed','protocol_sha256')
    caches={arm:{key:block(row) for key,row in rows.items()} for arm,rows in comparisons.items()}
    out=[]
    for key,index in comparisons['native'].items():
        if index['suite']!='plus':
            continue
        bit=f"clean_t{index['task_index']:02d}_i{index['init_state_id']:02d}"
        result={}
        record=None
        for name in SIDES:
            trial,baseline=comparisons[name][key],comparisons[name][bit]
            assert all(trial[f]==index[f] for f in fields)
            assert trial['checkpoint_sha256']==baseline['checkpoint_sha256'] and baseline['success']
            shifted,a=caches[name][key]
            clean,b=caches[name][bit]
            signature=(a,b)
            if record is None:
                record=signature
            else:
                assert signature==record
            assert all(a[f]==b[f] for f in ('proprio_sha256','post_warmup_simulator_state_sha256','instruction'))
            change=shifted-clean
            result[name]=dict(translation_rms=float(np.sqrt(np.mean(change[:,:3]**2))),
                              rotation_rms=float(np.sqrt(np.mean(change[:,3:6]**2))),
                              gripper_changed_steps=int(np.count_nonzero(change[:,6])),
                              success=bool(trial['success']))
        out.append(dict(case_id=key,task=index['task_index'],category=index['category'],clean=bit,sides=result))
    assert len(out)==count
    report=dict(utc=datetime.now(timezone.utc).isoformat(),original_fixed_exposed_cases=True,
                exact_same_initial_physics=True,all_first_eight_executed_steps_same_rng_rules=True,
                full_development=count==120,new_rollouts=0,policy_updates=0,
                action_command_units='simulator commands, not physical displacement',findings=summarize(out),
                rows=out,source_sha256=sources)
    dest=ROOT/'reports'/f'query_free_ood_clean_first_actions_plus{count}.json'
    if not dest.exists():
        with dest.open('x') as f:
            json.dump(report,f,indent=2);f.write('\n')
    print(report['findings'])


if __name__=='__main__':
    import argparse

    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('count',type=int,choices=(100,120))
    run(cli.parse_args().count)
