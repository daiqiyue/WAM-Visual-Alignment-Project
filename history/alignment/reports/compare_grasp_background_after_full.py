"""Compare the completed grasp policy with the best previous wrist policy by case."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from reports.verify_live_pairs import PAIR_KEYS, completed, fingerprint, load, runtime_evidence


ROOT = Path(__file__).resolve().parents[1]
GRASP = ROOT/'v159_carried_region_alignment'/'development'
WRIST = ROOT/'v129_motion_correspondence'/'development'/'summary.json'
PHYSICS = ROOT/'v149_background_contact_replay'/'first_and_later_movable_subjects.json'
REPORT = GRASP/'verified_grasp_wrist_overlap_full120.json'


def cases():
    p=GRASP/'plus_prefix120_paired_readback.json'
    complete=load(p)
    assert complete['metrics']['Plus']['cases']==120
    assert all(fingerprint(Path(path))==h for path,h in complete['sources_sha256'].items())
    for job in complete['jobs']:completed(job)
    wrist=load(WRIST)
    assert len(wrist['rows'])==280
    previous={r['case_id']:r for r in wrist['rows'] if r['suite']=='plus' and r['arm']=='correspondence'}
    original={}
    for shard in range(1,7):
        proof=load(GRASP/'aligned'/f'verified_shard{shard}.json')
        original.update({r['case_id']:r for r in proof['rows']})
    assert len(previous)==len(original)==len(complete['rows'])==120
    rows=[];groups=defaultdict(Counter)
    for row in complete['rows']:
        case=row['case_id'];a,b=previous[case],original[case]
        assert all(a[k]==b[k]==row[k] for k in PAIR_KEYS)
        assert runtime_evidence(a)[0]==runtime_evidence(b)[0] and bool(b['success'])==row['aligned']
        x,y=bool(a['success']),bool(b['success']);relation='same' if x==y else 'grasp_only' if y else 'wrist_only'
        for category in ('Plus',row['category']):
            groups[category].update(dict(cases=1,wrist=int(x),grasp=int(y),both_fail=int(not x and not y)))
            groups[category][relation]+=1
        rows.append(dict(case_id=case,task=row['task_index'],category=row['category'],wrist=x,grasp=y,
                         grasp_detached=row['detached'],same_start_verified=True))
    physics=load(PHYSICS)
    for path,h in physics['sources'].items():assert fingerprint(Path(path))==h
    lookup={r['case']:r for r in physics['rows']}
    background=[r for r in rows if r['category']=='Background Textures']
    assert len(background)==len(lookup)==40 and {r['case_id'] for r in background}==set(lookup)
    shared=[r for r in background if not r['wrist'] and not r['grasp']]
    physical=[lookup[r['case_id']] for r in shared if not lookup[r['case_id']]['success']]
    instruments=dict(common_aligned_background_failures=len(shared),also_failed_in_archived_native_20k=len(physical),
        no_new_predicate_in_archived_native_20k=sum(not r['new_goal_seen'] for r in physical),
        first_movable_subject_missing_in_archived_native_20k=sum(r['missing_first_subject_move'] for r in physical),
        first_movable_subject_missing_despite_on_time_closure_in_archived_native_20k=
            sum(r['missing_first_subject_move'] and not r['closed_command_delayed_or_absent'] for r in physical),
        scope='mechanics from original native20k trajectories only',background_cases=shared,archived_physical_rows=physical)
    result=dict(utc=datetime.now(timezone.utc).isoformat(),source_sha256={str(f):fingerprint(f) for f in (p,WRIST,PHYSICS)},
        scope='same 120 exposed three-category development cases, starts and RNG paired; checkpoints and methods differ',
        metrics=groups,background=instruments,rows=rows)
    with REPORT.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(dict(groups),{k:v for k,v in instruments.items() if not isinstance(v,list)})


if __name__=='__main__':cases()
