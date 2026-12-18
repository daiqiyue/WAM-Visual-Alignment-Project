"""Measure opening action changes on physically matched clean and Plus starts."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
ALIGN = HERE.parents[1]
STUDY = ALIGN/'teacher_mean_alignment'
CATEGORIES = ('Light Conditions', 'Background Textures', 'Sensor Noise')
STATE_FIELDS = ('raw_state','warm_state','proprio','instruction')
METRICS = ('translation_MAE','rotation_MAE','gripper_changed')


def read(p):
    return Path(p).read_bytes()


def load(p):
    return json.loads(read(p))


def sha(p):
    return hashlib.sha256(read(p)).hexdigest()


def csv_out(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inputs(historical, sources):
    if historical:
        path=ALIGN/'native_kv_alignment_followup/development/summary.json'
        groups=[path]
        archive=ALIGN/'native_kv_alignment_followup/results_review/CPU_7266430/receipt.json'
        assert load(archive)['inputs'][str(path)]['sha256']==sha(path)
        sources[str(archive)]=sha(archive)
        pairs=[('contact_native_15k','joint_current_kv')]
    else:
        pointer=load(STUDY/'LATEST.json')
        assert sha(pointer['path'])==pointer['sha256']
        report=load(pointer['path'])
        assert report['status']=='completed' and report['new_rollouts']==420
        sources[pointer['path']]=pointer['sha256']
        groups=[STUDY/'evaluations'/arm/'development/summary.json' for arm in ('mean_none','mean_task','mean_teacher')]
        assert all(report['proof_sources'][str(p)]==sha(p) for p in groups)
        pairs=[('mean_none','mean_teacher'),('mean_task','mean_teacher'),('mean_none','mean_task')]
    rows=[]
    for path in groups:
        summary=load(path)
        assert all(sha(p)==h for p,h in summary['proof_sources'].items())
        sources[str(path)]=sha(path)
        rows.extend(summary['rows'])
    return rows,pairs


def trial(r,case):
    p=Path(r['metadata']).parent
    assert r['protocol_sha256']==case['protocol'] and sha(p/'metadata.json')==r['metadata_sha256']
    assert sha(p/'actions.npy')==r['executed_action_array_sha256']
    meta=load(p/'metadata.json')
    for key in ('case_id','checkpoint_sha256','protocol_sha256','arm','steps','success'):
        assert meta[key]==r[key],key
    guard=load(p/'canonical_start_guard.json')
    assert guard['passed'] and sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
    start=guard['actual']
    assert start==load(case['canonical_start_reference'])
    assert hashlib.sha256(np.load(p/'initial_sim_state.npy',allow_pickle=False).tobytes()).hexdigest()==start['post_warmup_simulator_state_sha256']
    first=load(p/'first_input.json')
    assert all(first[key]==start[key] for key in ('proprio_sha256','image_sha256','wrist_sha256','instruction'))
    raw=load(p/'raw_initial_state_guard.json')
    assert raw['passed'] and raw['requested_init_state_id']==r['init_state_id']==case['spec']['init_state_id']
    reset=load(p/'reset.json')
    assert reset['counter']==reset['action_chunk_index']==reset['reference_cache_entries_after']==0
    with (p/'action_trace.jsonl').open() as f:
        trace=json.loads(f.readline())
    assert trace['all_finite'] and trace['shape']==[8,7] and trace['chunk']==trace['counter_before']==0
    assert (reset['RNG_seed'],trace['video_seed'],trace['action_seed'])==(7,7,8)
    actions=np.load(p/'actions.npy',allow_pickle=False)
    assert actions.shape==(r['steps'],7) and np.isfinite(actions).all()
    return dict(raw_state=raw['canonical_float64_sha256'],warm_state=start['post_warmup_simulator_state_sha256'],
                proprio=first['proprio_sha256'],instruction=first['instruction'],external=first['image_sha256'],
                wrist=first['wrist_sha256'],actions=actions[:8],row=r)


def compare_starts(clean,plus):
    cr,pr=clean['row'],plus['row']
    assert cr['checkpoint_sha256']==pr['checkpoint_sha256'] and all(cr[k]==pr[k] for k in ('arm','task_index','init_state_id','policy_seed'))
    coverage={key+'_equal':clean[key]==plus[key] for key in STATE_FIELDS}
    valid=all(coverage.values()) and min(len(clean['actions']),len(plus['actions']))==8
    row=dict(arm=pr['arm'],task=pr['task_index'],clean=cr['case_id'],ood=pr['case_id'],category=pr['category'],
             clean_success=int(cr['success']),ood_success=int(pr['success']),**coverage,
             external_changed=clean['external']!=plus['external'],wrist_changed=clean['wrist']!=plus['wrist'],
             eligible=valid,translation_MAE=None,rotation_MAE=None,gripper_changed=None)
    if valid:
        diff=np.abs(clean['actions'].astype(float)-plus['actions'].astype(float))
        row.update(translation_MAE=float(diff[:,:3].mean()),rotation_MAE=float(diff[:,3:6].mean()),
                   gripper_changed=int(np.any(diff[:,6])))
    return row


def analyze(historical):
    protocol_path=ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json'
    protocol=load(protocol_path)
    cases={r['case_id']:dict(r,protocol=protocol['identity_sha256']) for r in protocol['cases']}
    assert len(cases)==len(protocol['cases'])==140
    sources={str(p):sha(p) for p in (protocol_path,HERE/'protocol.md',Path(__file__).resolve())}
    rows,pairs=inputs(historical,sources)
    by_arm=defaultdict(dict)
    for row in rows:
        key=row['case_id']
        arm=row['arm']
        assert key not in by_arm[arm] and row['category']==cases[key]['category']
        by_arm[arm][key]=trial(row,cases[key])
    assert set(by_arm)=={a for pair in pairs for a in pair}
    output=[];groups=[]
    for arm,data in by_arm.items():
        assert data.keys()==cases.keys()
        clean={(x['row']['task_index'],x['row']['init_state_id']):x for x in data.values() if x['row']['suite']=='clean'}
        assert len(clean)==20
        for case in data.values():
            r=case['row']
            if r['suite']=='plus':
                output.append(compare_starts(clean[r['task_index'],r['init_state_id']],case))
        for cat in CATEGORIES:
            all_cases=[r for r in output if r['arm']==arm and r['category']==cat]
            assert len(all_cases)==40
            subset=[r for r in all_cases if r['eligible']]
            groups.append(dict(arm=arm,category=cat,ood_successes_all=sum(r['ood_success'] for r in all_cases),
                cases=40,eligible=len(subset),both_cameras_changed=sum(r['external_changed'] and r['wrist_changed'] for r in subset),
                translation_median=median(r['translation_MAE'] for r in subset) if subset else None,
                rotation_median=median(r['rotation_MAE'] for r in subset) if subset else None,
                different_gripper=sum(r['gripper_changed'] for r in subset)))
    comparisons=[]
    for a,b in pairs:
        left={r['ood']:r for r in output if r['arm']==a}
        right={r['ood']:r for r in output if r['arm']==b}
        assert left.keys()==right.keys()
        for cid,x in left.items():
            y=right[cid]
            assert all(x[k]==y[k] for k in ('task','category','clean','eligible','external_changed','wrist_changed',*[f+'_equal' for f in STATE_FIELDS]))
            delta={k+'_delta':y[k]-x[k] if x['eligible'] else None for k in METRICS}
            comparisons.append(dict(control=a,candidate=b,ood=cid,category=x['category'],task=x['task'],
                eligible=x['eligible'],ood_outcome_difference=y['ood_success']-x['ood_success'],**delta))
    out=HERE/(('historical' if historical else 'fixed20k')+'_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    csv_out(out/'per_case.csv',output)
    csv_out(out/'categories.csv',groups)
    csv_out(out/'contrasts.csv',comparisons)
    with (out/'summary.json').open('x') as f:
        json.dump(dict(scope='Exposed direct-development rollouts; first eight executed commands only.',
            comparisons=pairs,groups=groups,source_sha256=sources,added_rollouts=0),f,indent=2)
    print(out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=('historical','fixed20k'))
    analyze(parser.parse_args().cohort=='historical')
