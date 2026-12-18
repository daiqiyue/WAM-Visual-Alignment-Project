"""Read task goals and finger contacts on complete matched clean/background action archives."""
import csv
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from research_week_20261204.ood_failure_stages import replay
from research_week_20261204.verified_development import verified
from research_week_20261204.ood_failure_stages.replay import read as load, sha

HERE=Path(__file__).resolve().parent
WEEK=HERE.parent
ALIGN=WEEK.parent


def write_csv(path, records):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def first(values):
    indices=np.flatnonzero(values)
    return int(indices[0]) if len(indices) else None


def measurements(trace, case, arm, record):
    data=json.loads(trace)
    samples=data['samples']
    assert len(samples)==record['steps']+1 and samples[0][0] is None
    closed=np.array([bool(x[0]) for x in samples])
    predicates=np.array([x[-1] for x in samples],dtype=bool)
    assert np.flatnonzero(predicates.all(axis=1)).tolist()==([record['steps']] if record['success'] else [])
    rows=[]
    for i,goal in enumerate(data['goals']):
        p=predicates[:,i]; end=bool(p[-1]);ever=bool(p.any())
        subj=data['subject_bodies'][goal[1]]
        j=data['subjects'].index(subj)
        movable=data['movable'][j]
        placement=goal[0].lower() in ('in','on')
        assert not placement or movable
        touch=first([s[1][j]!=0 for s in samples])
        contact=closed & np.array([s[1][j]==3 for s in samples])
        grip=first(np.lib.stride_tricks.sliding_window_view(contact,3).all(axis=1))
        z=np.array([s[2][j][2] for s in samples]);rise_after=None
        if grip is not None:
            rise_after=float(z[grip+2:].max()-z[0])*100
        if end: stage='achieved_at_end'
        elif ever:stage='achieved_then_lost'
        elif not placement:stage='fixture_condition_never_met'
        elif touch is None:stage='no_finger_contact'
        elif grip is None:stage='contact_without_sustained_bilateral'
        elif rise_after<=2:stage='bilateral_without_2cm_lift'
        else:stage='bilateral_and_lift_without_placement'
        rows.append(dict(case=case['case_id'],task=case['task_index'],start=case['spec']['init_state_id'],category=case['category'],
                         arm=arm,success=int(record['success']),steps=record['steps'],goal=' '.join(goal),subject=subj,
                         placement=int(placement),stage=stage,first_achieved=first(p),retained=int(end),first_contact=touch,
                         first_three_closed_bilateral=grip,peak_lift_after_grip_cm=rise_after))
    return rows


def trace_cache():
    entries={}
    for src in [WEEK/'ood_failure_stages/CPU_7540607/completed.json',Path(load(WEEK/'endpoint_stage_replay/baseline_complete.json')['trace_receipt'])]:
        for tag,d in load(src)['traces'].items():
            entries[tag.split('/')[0],d['actions']]=(Path(d['file']),d['sha256'],d['initial_max_abs_delta'])
    clean=load(WEEK/'two_pot_clean/CPU_7539801/completed.json')
    prior=load(WEEK/'two_pot_clean/plan.json')
    for tag,d in clean['traces'].items():
        arm,cid=tag.split('/')
        if arm=='mean_none_20k':
            # The corresponding trial is revalidated with the full action digest before reuse.
            row=next(r for r in load(ALIGN/'teacher_mean_alignment/evaluations/mean_none/development/verified_shard0.json')['rows'] if r['case_id']==cid)
            assert row['executed_action_array_sha256'] in json.dumps(prior[cid] if cid in prior else prior)
            entries[cid,row['executed_action_array_sha256']]=(Path(d['path']),d['sha256'],d['initial_sim_max_delta'])
    return entries


def run(cohort):
    from simulator_logging import prepare_simulator_logging
    from v291_refresh_failure_physics.replay import artifact,simulate
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    os.environ['LIBERO_CONFIG_PATH']=str(replay.ROOT/'phase1/configs/libero');sys.path.insert(0,str(replay.VENDOR))
    lock=load(HERE/'plan.json');assert all(sha(p)==v for p,v in lock['sources'].items())
    task=int(os.environ['SLURM_ARRAY_TASK_ID'])
    job=os.environ['SLURM_JOB_ID']
    out=HERE/cohort/('task_%02d_'%task+job);out.mkdir(parents=True)
    prepare_simulator_logging(out)
    protocol=load(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')
    manifest=load(WEEK/'research_manifest.json')['existing_fixed_experiment']
    assert protocol['identity_sha256']==manifest['locked_development_protocol']
    allcases=protocol['cases'];ids=[c['case_id'] for c in allcases]
    targets=load(ALIGN/'v243_target_approach/plan.json')['cases']
    chosen=[c for c in allcases if c['task_index']==task and c['category'] in ('Clean','Background Textures')]
    assert len(chosen)==6 and [c['case_id'] for c in chosen]==lock['by_task'][str(task)]
    cache=trace_cache()
    allrows=[];proofs=[];source={}
    for arm in lock['cohorts'][cohort]:
        records=verified(arm,manifest,ids,source)
        assert len(records)==140
        starts={}
        for c in chosen:
            cid=c['case_id'];row=records[cid];root=Path(row['metadata']).parent
            assert sha(row['metadata'])==row['metadata_sha256'] and sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
            canon=load(c['canonical_start_reference'])
            guard=load(root/'raw_initial_state_guard.json')
            sid=c['spec']['init_state_id']
            identity=(guard['canonical_float64_sha256'],canon['post_warmup_simulator_state_sha256'],canon['proprio_sha256'],canon['instruction'],c['spec']['policy_seed'])
            if c['suite']=='clean':starts[sid]=identity
            assert identity==starts[sid]
            spec=c['spec']['base_task_name']
            entry=dict(case=c,initial=str(replay.BASE_TASK/'init_files/libero_10'/f'{spec}.pruned_init'),
                       bddl=str(replay.BASE_TASK/'bddl_files/libero_10'/f'{spec}.bddl'),target=targets[f'clean_t{task:02}_i{sid:02}']['target'])
            rec=artifact(root,bool(row['success']),row['steps'],row['executed_action_array_sha256'],c)
            cached=cache.get((cid,row['executed_action_array_sha256']))
            if cached:
                path,digest,delta=cached
                assert sha(path)==digest
                raw=path.read_bytes()
            else:
                with TemporaryDirectory(dir=out) as tmp:
                    path=Path(tmp)/'trace.json'
                    result=simulate(entry,rec,path)
                    assert result['same_recorded_outcome'] and result['steps']==row['steps']
                    delta=result['initial_sim_max_delta']
                    raw=path.read_bytes();digest=sha(path)
                path=out/f'{arm}_{cid}.json.gz'
                path.write_bytes(gzip.compress(raw,compresslevel=3,mtime=0))
            assert delta is not None and delta<1e-10
            allrows+=measurements(raw,c,arm,row)
            proofs.append(dict(case=cid,arm=arm,steps=rec['steps'],success=rec['score'],actions=rec['action_sha256'],
                               trace=str(path),raw_sha256=digest,reused=bool(cached),initial_sim_max_delta=delta))
            print(arm,cid,rec['score'],rec['steps'],flush=True)
    write_csv(out/'goals.csv',allrows)
    (out/'completed.json').write_text(json.dumps(dict(task=task,cohort=cohort,job=job,plan=sha(HERE/'plan.json'),
        traces=proofs,goals_sha256=sha(out/'goals.csv'),source_hashes=source,new_policy_rollouts=0),indent=2))
if __name__=='__main__':run(sys.argv[1])
