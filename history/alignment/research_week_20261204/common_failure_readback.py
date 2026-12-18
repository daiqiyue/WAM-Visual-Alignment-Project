"""Measure policy changes on the previously locked 14-policy failure cohort."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parent
ARCHIVE=ALIGN/'v445_archived_policy_coverage/completed.json'
ANCHOR=ALIGN/'v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
LOCK=HERE/'common_failure_plan.json'
SAME=('task_index','category','suite','perturbation','init_state_id','policy_seed','protocol_sha256')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    old=read(ARCHIVE)
    assert sha(ARCHIVE.with_name('plan.json'))==old['plan_sha256']
    cases={r['case_id']:r for r in read(ANCHOR)['rows']}
    prior=old['matrix']
    assert len(cases)==140 and len(prior)==14 and all(row.keys()==cases.keys() for row in prior.values())
    config=read(ALIGN/'teacher_mean_alignment/training_plans/mean_teacher.json')
    assert set(config['development']['cases'])==cases.keys()
    assert all(row['protocol_sha256']==config['development']['protocol'] and
               prior['v184'][case]==row['candidate'] for case,row in cases.items())
    locked={}
    for case,row in cases.items():
        solved=sum(r[case] for r in prior.values())
        locked[case]=dict(**{k:row[k] for k in SAME},previous_successes=solved,
                         common_failure=solved==0,v184_success=prior['v184'][case],
                         v184_first_object_stage=old['claims']['stages'].get(case))
    hard={k for k,v in locked.items() if v['common_failure']}
    assert hard==set(old['synopsis']['Plus']['failed_all']) and len(hard)==39
    assert set(old['claims']['stages'])=={k for k in hard if cases[k]['category']=='Background Textures'}
    assert not (ALIGN/'teacher_mean_alignment/LATEST.json').exists()
    plan=dict(sources={str(p):sha(p) for p in (Path(__file__),ARCHIVE,ARCHIVE.with_name('plan.json'),ANCHOR)},
        arms_in_reference=list(prior),cases=locked,groups=['clean','OOD_historically_solved','OOD_common_failure'],
        definition='All fourteen archived policies failed at the same start. Any prior success puts that case in the other OOD group. No policy selection at deployment. All 140 cases retained.',
        comparison='For each arm count successes and denominator. For predeclared matched pairs also report both switch directions in every stratum and category. Physics stage describes the old v184 trajectory only.',
        future_pairs=[['mean_none','mean_teacher'],['mean_task','mean_teacher'],['mean_none','mean_task']],
        endpoint='Three fixed final 20000-update checkpoints, after existing audit of all 420 outcomes. No new scoring or training.')
    with LOCK.open('x') as stream:
        json.dump(plan,stream,indent=2)
        stream.write('\n')


def table(path,rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(historical):
    plan=read(LOCK);cases=plan['cases']
    assert all(sha(p)==d for p,d in plan['sources'].items())
    archived_native=read(ARCHIVE)['matrix']['v216_native']
    sources={str(LOCK):sha(LOCK)}
    if historical:
        native='contact_native_15k'
        folder=ALIGN/'policy_reference_alignment/evaluations'
        files={native:ALIGN/'native_kv_alignment_followup/development/summary.json',
            'joint_current_kv':ALIGN/'native_kv_alignment_followup/development/summary.json',
            'kv_weight_stronger':ALIGN/'native_kv_weight_followup/development/summary.json',
            'reference_control':folder/'reference_control/development/summary.json',
            'reference_and_KV':folder/'reference_and_KV/development/summary.json'}
        pairs=[(native,'joint_current_kv'),(native,'kv_weight_stronger'),('reference_control','reference_and_KV')]
    else:
        folder=ALIGN/'teacher_mean_alignment'
        ptr=read(folder/'LATEST.json');assert sha(ptr['path'])==ptr['sha256']
        report=read(ptr['path']);assert report['status']=='completed' and report['new_rollouts']==420
        sources[ptr['path']]=ptr['sha256']
        pairs=plan['future_pairs']
        files={arm:folder/'evaluations'/arm/'development/summary.json' for arm in ('mean_none','mean_task','mean_teacher')}
        assert all(report['proof_sources'][str(p)]==sha(p) for p in files.values())
    trials=[];by_arm={}
    for arm,path in files.items():
        result=read(path);sources[str(path)]=sha(path)
        assert all(sha(f)==d for f,d in result['proof_sources'].items())
        own=[r for r in result['rows'] if r['arm']==arm]
        assert len(own)==140 and {r['case_id'] for r in own}==cases.keys() and len({r['checkpoint_sha256'] for r in own})==1
        by_arm[arm]={}
        for r in own:
            case=r['case_id'];ref=cases[case]
            assert all(r[k]==ref[k] for k in SAME)
            meta=read(r['metadata'])
            assert sha(r['metadata'])==r['metadata_sha256'] and meta['status']=='completed' and r['steps']>0
            assert (meta['case_id'],meta['success'],meta['steps'],meta['checkpoint_sha256'])==(case,r['success'],r['steps'],r['checkpoint_sha256'])
            assert r['success'] in (0,1)
            by_arm[arm][case]=int(r['success'])
            if arm=='contact_native_15k':
                assert r['success']==archived_native[case]
            trials.append(dict(case_id=case,arm=arm,category=r['category'],task=r['task_index'],init=r['init_state_id'],
                historical_success_count=ref['previous_successes'],old_v184_stage=ref['v184_first_object_stage'],
                success=r['success'],checkpoint_sha256=r['checkpoint_sha256'],metadata=r['metadata'],metadata_sha256=r['metadata_sha256']))
    cohorts={'clean':[k for k,r in cases.items() if r['suite']=='clean']}
    for subset,hard in [('OOD_common_failure',True),('OOD_historically_solved',False)]:
        selected=[k for k,r in cases.items() if r['suite']=='plus' and r['common_failure']==hard]
        cohorts[subset]=selected
        for cat in ('Light Conditions','Background Textures','Sensor Noise'):
            cohorts[subset+'/'+cat]=[k for k in selected if cases[k]['category']==cat]
    scores=[];contrasts=[]
    for group,keys in cohorts.items():
        for arm,by_case in by_arm.items():
            positives=[k for k in keys if by_case[k]]
            scores.append(dict(group=group,arm=arm,successes=len(positives),trials=len(keys),
                               success_ids=' '.join(positives)))
        for base,arm in pairs:
            wins=[k for k in keys if by_arm[arm][k] and not by_arm[base][k]]
            losses=[k for k in keys if not by_arm[arm][k] and by_arm[base][k]]
            contrasts.append(dict(group=group,arm=arm,control=base,trials=len(keys),wins=len(wins),losses=len(losses),
                win_ids=' '.join(wins),loss_ids=' '.join(losses)))
    name='historical' if historical else 'final20k'
    out=HERE/('common_failure_'+name+'_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    table(out/'case_outcomes.csv',trials);table(out/'scores.csv',scores);table(out/'paired.csv',contrasts)
    (out/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(json.dumps([r for r in scores if r['group']=='OOD_common_failure'],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['freeze','historical','final20k'])
    mode=parser.parse_args().mode
    if mode=='freeze':
        freeze()
    else:
        analyze(mode=='historical')
