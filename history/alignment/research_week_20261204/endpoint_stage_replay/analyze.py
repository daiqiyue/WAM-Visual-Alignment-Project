"""Reuse or replay recorded commands for every selected OOD success discordance."""
import csv
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from research_week_20261204.ood_failure_stages import replay
from research_week_20261204.ood_failure_stages.replay import read,sha,save
from research_week_20261204.verified_development import shared_scores,verified

HERE=Path(__file__).resolve().parent
WEEK=HERE.parent
ALIGN=WEEK.parent
STUDY=ALIGN/'teacher_mean_alignment'

def table(p,columns,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)

def run(stage):
    lock=read(HERE/'protocol.json')
    assert stage in ('baseline','aligned') and all(sha(f)==h for f,h in lock['sources'].items())
    folder=HERE/stage/('run_'+os.environ['SLURM_JOB_ID'])
    folder.mkdir(parents=True)
    manifest=read(WEEK/'research_manifest.json')['existing_fixed_experiment']
    protocol=read(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')
    assert protocol['identity_sha256']==manifest['locked_development_protocol']
    specs={c['case_id']:c for c in protocol['cases']}; cases=list(specs)
    targets=read(ALIGN/'v243_target_approach/plan.json')['cases']
    inputs={}; arms={}
    for arm in (['mean_none'] if stage=='baseline' else manifest['arms']):
        r=verified(arm,manifest,cases,inputs)
        assert list(r)==cases
        arms[arm]=r
    if stage=='baseline':
        parent=ALIGN/'v184_query_free_wrist_policy/development/summary.json';inputs[str(parent)]=sha(parent)
        old={r['case_id']:r for r in read(parent)['rows'] if r['arm']=='query_free_wrist_alignment'}
        assert {r['checkpoint_sha256'] for r in old.values()}=={manifest['common_initialization']['receipt']['sha256']}
        arms={'parent':old,**arms}
    pairs=lock['pairs'][stage]
    selected=set()
    for left,right in pairs:
        comparison=shared_scores(arms[left],arms[right])['metrics']['OOD']
        assert comparison['n']==120
        selected.update(comparison['gains']+comparison['regressions'])
    index={}
    def register(cid,key,file,digest,delta):
        trace=Path(file)
        if cid in selected:
            assert delta<1e-10 and sha(trace)==digest
            index[cid,key]=dict(trace=str(trace),sha256=digest,initial_sim_max_delta=delta)
    legacy=ALIGN/'v291_refresh_failure_physics/verified.json'
    for r in read(legacy)['rows']:
        for rec in r['events'].values():
            if rec['same_recorded_outcome']:
                register(r['case_id'],rec['command_sha256'],rec['trace'],rec['sha256'],rec['initial_sim_max_delta'])
    receipts=[WEEK/'ood_failure_stages/CPU_7540607/completed.json']
    if stage=='aligned':
        baseline_stage=read(HERE/'baseline_complete.json')
        receipts.append(Path(baseline_stage['trace_receipt']))
    for p in receipts:
        inputs[str(p)]=sha(p)
        for tag,v in read(p)['traces'].items():
            register(tag.split('/')[0],v['actions'],v['file'],v['sha256'],v['initial_max_abs_delta'])
    plan={}
    for cid,c in specs.items():
        if cid not in selected:continue
        assert cid.startswith('plus_') and sha(c['canonical_start_reference'])==c['canonical_reference_sha256']
        initial_id=c['spec']['init_state_id'];task=c['spec']['base_task_name']
        entry=dict(case=c,initial=str(replay.BASE_TASK/'init_files/libero_10'/f'{task}.pruned_init'),
                   bddl=str(replay.BASE_TASK/'bddl_files/libero_10'/f'{task}.bddl'),
                   target=targets[f"clean_t{c['task_index']:02}_i{initial_id:02}"]['target'])
        source_paths=[Path(entry['initial']),Path(entry['bddl']),Path(c['canonical_start_reference'])]
        policies={}
        for arm,rs in arms.items():
            row=rs[cid];meta=Path(row['metadata']);root=meta.parent
            assert sha(meta)==row['metadata_sha256'] and sha(root/'actions.npy')==row['executed_action_array_sha256']
            rec=dict(path=str(root),success=bool(row['success']),steps=row['steps'],actions=row['executed_action_array_sha256'])
            cached=index.get((cid,rec['actions']))
            if cached:
                rec['reuse']=cached;source_paths.append(Path(cached['trace']))
            policies[arm]=rec
            source_paths.extend(root/f for f in ('actions.npy','metadata.json','raw_initial_state_guard.json','canonical_start_guard.json','initial_sim_state.npy'))
        inputs.update({str(p):sha(p) for p in source_paths})
        plan[cid]=dict(entry=entry,policies=policies)
    save(folder/'plan.json',dict(cases=plan,source_sha256=inputs,protocol=protocol['identity_sha256'],selection=lock['selection'][stage]))
    out=folder/('CPU_'+os.environ['SLURM_JOB_ID'])
    if plan:
        with patch.object(replay,'HERE',folder):replay.run()
        with (out/'predicates.csv').open() as f: goalrows=list(csv.DictReader(f))
    else:
        out.mkdir()
        table(out/'predicates.csv',['case','policy','predicate','first_true','true_at_end'],[])
        save(out/'completed.json',dict(plan_sha256=sha(folder/'plan.json'),traces={},policy_rollouts_added=0))
        goalrows=[]
    contrasts=[]
    for cid,record in plan.items():
        for left,right in pairs:
            old,new=(arms[a][cid] for a in (left,right))
            if old['success']==new['success']:continue
            fail_arm=right if not new['success'] else left
            fail=[r for r in goalrows if r['case']==cid and r['policy']==fail_arm]
            assert fail and any(r['true_at_end']=='False' for r in fail)
            missing=[r['predicate'] for r in fail if r['true_at_end']=='False']
            retained=[r['predicate'] for r in fail if r['true_at_end']=='True']
            lost=[r['predicate'] for r in fail if r['true_at_end']=='False' and r['first_true']!='']
            contrasts.append(dict(case=cid,task=old['task_index'],category=old['category'],comparison=right+'_vs_'+left,
                                  change='gain' if new['success'] else 'loss',failed_policy=fail_arm,
                                  missing_at_end=' | '.join(missing),retained_at_end=' | '.join(retained),
                                  achieved_then_lost=' | '.join(lost),left_video=old['video'],right_video=new['video']))
    columns=['case','task','category','comparison','change','failed_policy','missing_at_end','retained_at_end','achieved_then_lost','left_video','right_video']
    table(out/'changes.csv',columns,contrasts)
    tracefile=out/'completed.json';traces=read(tracefile)['traces']
    result=dict(stage=stage,pairs=pairs,cases=len(plan),traces=len(traces),reused=sum(x['reused'] for x in traces.values()),
                new_scored_rollouts=0,trace_receipt=str(tracefile),trace_sha256=sha(tracefile),cases_csv=str(out/'changes.csv'),
                csv_sha256=sha(out/'changes.csv'),protocol_sha256=sha(HERE/'protocol.json'))
    assert len(traces)==len(plan)*len(arms)
    save(HERE/(stage+'_complete.json'),result)
    print(json.dumps(result),flush=True)
if __name__=='__main__':run(sys.argv[1])
