"""Count independently verified prefixes; compare policies only on common case IDs."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parent
STUDY=ALIGN/'teacher_mean_alignment'
ARMS=('mean_none','mean_task','mean_teacher')
CATEGORIES=('Clean','OOD','Light Conditions','Background Textures','Sensor Noise')


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(arm, manifest, cases, sources):
    location=STUDY/'evaluations'/arm/'development'
    paths=sorted(location.glob('verified_shard*.json'))
    if not paths:
        return {}
    plan=load(location/'plan.json')
    assert plan['cases']==cases and plan['protocol']==manifest['locked_development_protocol']
    assert plan['arm']==arm and plan['point']['step']==30000 and plan['exposed_development_only']
    assert plan['training_plan']==manifest['training_plan_identities'][arm]
    sources[str(location/'plan.json')]=sha(location/'plan.json')
    records={}
    for i,path in enumerate(paths):
        assert path.name==f'verified_shard{i}.json'
        proof=load(path)
        raw=location/f'shard{i}'/('GPU_'+proof['job'])/'status.json'
        status=load(raw)
        assert status['status']=='completed' and status['job']==proof['job']
        assert status['reset']['all_four_exact'] and status['IPC']['bitwise_equal_physical_actions']
        assert proof['eval_plan_sha256']==status['eval_plan_sha256']==plan['identity_sha256']
        assert [r['case_id'] for r in proof['rows']]==cases[20*i:20*(i+1)]
        for scored,row in zip(status['results'],proof['rows'],strict=True):
            cid=row['case_id']
            assert row['arm']==arm and row['checkpoint_sha256']==plan['point']['receipt']['sha256']
            assert row['protocol_sha256']==plan['protocol'] and cid not in records
            assert (cid,row['success'],row['steps'])==(scored['case_id'],scored['success'],scored['steps'])
            records[cid]=row
        sources[str(path)]=sha(path);sources[str(raw)]=sha(raw)
    return records


def shared_scores(left,right):
    ids=sorted(left.keys() & right.keys())
    paired={};tasks=Counter()
    for cid in ids:
        a,b=left[cid],right[cid]
        assert all(a[k]==b[k] for k in ('task_index','suite','category','init_state_id','perturbation','policy_seed','protocol_sha256'))
        if b['suite']=='plus':
            tasks[b['task_index']]+=1
    for group in CATEGORIES:
        keys=[cid for cid in ids if right[cid]['category']==group or (group=='OOD' and right[cid]['suite']=='plus')]
        paired[group]=dict(n=len(keys),reference=sum(left[c]['success'] for c in keys),candidate=sum(right[c]['success'] for c in keys),
                           gains=[c for c in keys if right[c]['success']>left[c]['success']],
                           regressions=[c for c in keys if right[c]['success']<left[c]['success']])
    return dict(ood_cases_by_task=dict(tasks),metrics=paired)


def main():
    cfg=HERE/'research_manifest.json'
    manifest=load(cfg)['existing_fixed_experiment']
    path=ALIGN/'v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
    parent=load(path)
    assert parent['checkpoints']['candidate']==manifest['common_initialization']['receipt']['sha256']
    cases=load(STUDY/'training_plans/mean_none.json')['development']['cases']
    assert len(cases)==len(set(cases))==140
    init={r['case_id']:dict(r,success=r['candidate']) for r in parent['rows']}
    assert set(init)==set(cases)
    assert parent['protocol']==manifest['locked_development_protocol']
    sources={str(p):sha(p) for p in [cfg,path,Path(__file__).resolve()]}
    arms={arm:verified(arm,manifest,cases,sources) for arm in ARMS}
    result=dict(rows_verified={a:len(rs) for a,rs in arms.items()},comparisons={},sources=sources,
                single_seed=True,exposed_development_only=True,planned_rows=420)
    pairs=[('parent',arm) for arm in ARMS]+[('mean_none','mean_task'),('mean_none','mean_teacher'),('mean_task','mean_teacher')]
    for a,b in pairs:
        result['comparisons'][b+'_vs_'+a]=shared_scores(init if a=='parent' else arms[a],arms[b])
    out=HERE/'verified_development'/('_'.join(str(len(arms[a])) for a in ARMS)+'.json')
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        assert load(out)==json.loads(json.dumps(result))
    else:
        temp=out.with_suffix('.tmp')
        temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(out)
    print(out, result['rows_verified'],flush=True)


if __name__=='__main__':main()
