"""Strict full case accounting, preserved failures, paired task descriptions and cost."""
from datetime import datetime,timezone
import os
from pathlib import Path
import json
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v16.evaluation.report import account
from .common import ROOT,BASE,EV,ORDER,LABELS,GROUPS,read,sha,selected_plan,source_gate,shard_out


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert not (EV/'summary.json').exists()
    plan=selected_plan();training,old,source=source_gate();model=plan['models'][0]
    jobs=read(EV/'jobs.json')['jobs'];refs=read(EV/'references.json')
    rows=[];values={};costs=[];restores=[];latency=[]
    mapping={r['case_id']:r for r in read(ROOT/'alignment/v18/post_analysis_revision1/case_mapping.json')['cases']}
    def collect(selected,spec,out,case,setting,origin):
        row,value=audit_case(selected,spec,out,case);info=mapping[case['case_id']]
        row.update(setting=setting,training_seed=0,source=origin,perturbation_suffix=info['perturbation_suffix'],
            benchmark_difficulty_level=info['benchmark_difficulty_level'],optical_family=info['optical_family'],optical_severity=info['optical_severity'])
        assert (setting,case['case_id']) not in values
        rows.append(row);values[setting,case['case_id']]=value
    for shard in range(4):
        cost=account(jobs[str(shard)]['GPU']);assert cost['state']=='COMPLETED' and cost['exit_code']=='0:0';costs.append(cost)
        out=shard_out(shard);status=read(out/'status.json')
        assert status['status']=='completed' and status['completed_trials']==status['planned_trials']==10
        assert {r['case_id'] for r in status['results']}==set(source['shards'][shard]['case_ids'])
        restore=read(out/'checkpoint_restore_exact.json')
        assert restore['passed'] and restore['restored_tensors']==342 and restore['policy_tensors']==336 and restore['domain_classifier_removed']
        restores.append(dict(shard=shard,**restore))
        timing=status['neural_chunk_latency_seconds']
        latency.append(dict(setting='domain_adversarial_decay',shard=shard,GPU_job=cost['job_id'],
            median_native_chunk_seconds=timing['median'],chunks=timing['count'],scope=timing['scope'],
            peak_allocated_bytes=status['parent_policy_peak_allocated_bytes'],online_classifier=False,online_teacher=False))
        for case in plan['cases']:
            if case['case_id'] not in source['shards'][shard]['case_ids']:continue
            guard=read(out/case['suite']/case['case_id']/'canonical_start_guard.json')
            assert guard['passed'] and guard['before_first_policy_action'] and guard['initial_physics_exact'] and guard['first_input_exact']
            assert guard['policy_calls_before']==guard['RNG_operations']==0
            collect(plan,model,out,case,'domain_adversarial_decay','new v25 fixed5000 independent C0 exposed development')
    from v21.evaluation.common import selected_plan as reference_plan
    reference=reference_plan();assert reference['cases']==plan['cases']
    for r in refs['records']:
        assert sha(r['metadata'])==r['metadata_sha256']
        spec=next(m for m in reference['models'] if m['mode']==r['mode'])
        case=next(c for c in reference['cases'] if c['case_id']==r['case_id'])
        collect(reference,spec,Path(r['metadata']).parents[2],case,r['setting'],'read-only original v21 canonical reference')
    assert len(rows)==len(values)==120
    pairs=[]
    for control in ORDER[:2]:
        for case in plan['cases']:
            pairs.append(dict(paired(values[control,case['case_id']],values['domain_adversarial_decay',case['case_id']],case,control),method='domain_adversarial_decay',training_seed=0))
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    rates=[];differences=[]
    draws=np.random.default_rng(source['task_bootstrap']['seed']).integers(0,10,(source['task_bootstrap']['repeats'],10))
    for setting in ORDER:
        for group in GROUPS:
            subset=[r for r in rows if r['setting']==setting and member(r,group)]
            assert len(subset)==(30 if group=='OOD' else 10)
            n=sum(r['success'] for r in subset);rates.append(dict(setting=setting,group=group,successes=n,trials=len(subset),rate=n/len(subset)))
    for control in ORDER[:2]:
        for group in GROUPS:
            subset=[p for p in pairs if p['control']==control and member(p,group)]
            delta=np.array([sum(int(p['method_success'])-int(p['control_success']) for p in subset if p['task_index']==t) for t in range(10)])
            den=np.array([sum(p['task_index']==t for p in subset) for t in range(10)]);assert np.all(den>0)
            bootstrap=100*delta[draws].sum(1)/den[draws].sum(1)
            differences.append(dict(control=control,group=group,difference_pp=float(100*delta.sum()/den.sum()),
                descriptive_task_percentile2p5_pp=float(np.percentile(bootstrap,2.5)),descriptive_task_percentile97p5_pp=float(np.percentile(bootstrap,97.5)),
                gains=[p['case_id'] for p in subset if p['comparison']=='gain'],losses=[p['case_id'] for p in subset if p['comparison']=='loss'],
                net_positive_tasks=np.flatnonzero(delta>0).tolist(),net_negative_tasks=np.flatnonzero(delta<0).tolist()))
    ood=next(d for d in differences if d['control']=='background_aug' and d['group']=='OOD')
    clean=next(d for d in differences if d['control']=='background_aug' and d['group']=='Clean')
    rule=source['replication_gate'];net=len(ood['gains'])-len(ood['losses'])
    priority=dict(rule=rule,net_OOD_successes=net,net_positive_tasks=len(ood['net_positive_tasks']),
        clean_difference_pp=clean['difference_pp'],passed=net>=rule['minimum_net_OOD_gains'] and len(ood['net_positive_tasks'])>=rule['minimum_net_positive_tasks'] and clean['difference_pp']>=0)
    smoke=read(BASE/'evidence/smoke_submission.json');full=read(BASE/'evidence/full_submission.json')
    for job in list(smoke['GPU_jobs'].values())+[full['GPU_job']]:
        cost=account(job);assert cost['state']=='COMPLETED' and cost['exit_code']=='0:0';costs.append(cost)
    assert len({r['job_id'] for r in costs})==len(costs)==6
    for name,value in [('by_case.csv',rows),('paired_cases.csv',pairs),('success_rates.csv',rates),('paired_differences.csv',differences),('inference_per_shard.csv',latency)]:write_csv(EV/name,value)
    result=dict(status='completed40_new_plus80_reused_exposed_development',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),plan_sha256=training['identity_sha256'],
        evaluation_source_sha256=source['identity_sha256'],new_valid_trials=40,reused_valid_trials=80,
        summary=rates,paired_differences=differences,replication_priority=priority,
        actual_checkpoint_restores=restores,all40_pre_action_canonical_guards_passed=True,
        GPU_accounting=costs,GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs),
        failures=sum(not r['success'] for r in rows if r['setting']=='domain_adversarial_decay'),valid_infrastructure_errors=0,
        online_teacher=False,online_classifier=False,formal_or_reserved=False,goal_achieved=False,
        AI_video_review='pending',human_reviews=0,metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows},
        limits='One adaptively selected development seed; coefficient_decay is the only new factor versus parent DANN. Parent shared zero tests and old controls are not recharged.40 exposed cases/10 task-init groups, three visual perturbation families of LIBERO10/Long, not full LIBERO-Plus. Descriptive task bootstrap, not calibrated significance. Paired starts/noise rules, subsequent states diverge. No new final/reserved results. Original warm native expert, not scratch-head training.')
    with (EV/'summary.json').open('x') as f:json.dump(result,f,indent=2)
    lines=['# v25 domain adversarial: fixed development comparison','',result['limits'],'',
        '| Setting | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for setting,label in zip(ORDER,LABELS):
        selected=[next(r for r in rates if r['setting']==setting and r['group']==g) for g in GROUPS]
        lines.append('| '+label+' | '+' | '.join(f"{r['successes']}/{r['trials']} ({r['rate']*100:.1f}%)" for r in selected)+' |')
    lines+=['','Paired gains/losses and task intervals:','',json.dumps(differences,indent=2),'',
        'Predeclared replication priority, not proof of improvement:','',json.dumps(priority,indent=2),'',
        f"Allocated GPU seconds: {result['GPU_seconds']}; old controls are not recharged.",'',
        'Training domain classification/alignment loss is not a control outcome. C0 saw libero_all before release; all post-training uses LIBERO-10 only. All policy failures retained.']
    (EV/'report.md').write_text('\n'.join(lines)+'\n')
    print({k:v for k,v in result.items() if k in ['status','summary','replication_priority','GPU_seconds','failures']})

if __name__=='__main__':main()
