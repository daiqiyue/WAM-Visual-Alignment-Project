"""All80 new trials and80 old references; primary full-vs-full paired contrast."""
import json
import os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v16.evaluation.report import account
from .common import HERE,BASE,EV,ROOT,MODES,ORDER,LABELS,GROUPS,REFERENCES,read,sha,selected_plan,source_gate,shard_out


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    plan=selected_plan();training,_,source=source_gate();jobs=read(EV/'jobs.json')['jobs']
    assert not (EV/'summary.json').exists()
    rows=[];values={};restores=[];cost=[];latencies=[]
    mapping={r['case_id']:r for r in read(ROOT/'alignment/v18/post_analysis_revision1/case_mapping.json')['cases']}
    def collect(selected,spec,out,case,setting,origin):
        row,value=audit_case(selected,spec,out,case);info=mapping[case['case_id']]
        row.update(setting=setting,training_seed=0,source=origin,
            perturbation_suffix=info['perturbation_suffix'],benchmark_difficulty_level=info['benchmark_difficulty_level'],
            optical_family=info['optical_family'],optical_severity=info['optical_severity'])
        assert (setting,case['case_id']) not in values
        rows.append(row);values[setting,case['case_id']]=value
    for mode,setting in zip(MODES,ORDER[2:]):
        model=next(m for m in plan['models'] if m['mode']==mode)
        for shard in range(4):
            job=account(jobs[mode+':'+str(shard)]['GPU']);assert job['state']=='COMPLETED' and job['exit_code']=='0:0';cost.append(job)
            out=shard_out(mode,shard);s=read(out/'status.json');restore=read(out/'checkpoint_restore_exact.json')
            assert s['status']=='completed' and s['completed_trials']==s['planned_trials']==len(s['results'])==10
            assert {r['case_id'] for r in s['results']}==set(source['shards'][shard]['case_ids'])
            assert restore['passed'] and restore['tensors']==model['trainable_tensors'] and restore['all_parameters_exact']
            assert restore['BF16_base_elements']==163073544 and restore['native_dtype']=='torch.bfloat16'
            restores.append(dict(setting=setting,shard=shard,**restore))
            timing=s['neural_chunk_latency_seconds']
            latencies.append(dict(setting=setting,shard=shard,GPU_job=job['job_id'],
                median_native_chunk_seconds=timing['median'],measured_chunks=timing['count'],
                parent_policy_peak_allocated_bytes=s['parent_policy_peak_allocated_bytes'],scope=timing['scope'],
                pooled_median='unavailable; raw timings not stored',online_external_teacher=False))
            for case in plan['cases']:
                if case['case_id'] not in source['shards'][shard]['case_ids']:continue
                guard=read(out/case['suite']/case['case_id']/'canonical_start_guard.json')
                assert guard['passed'] and guard['initial_physics_exact'] and guard['first_input_exact']
                assert guard['before_first_policy_action'] and guard['policy_calls_before']==guard['RNG_operations']==0
                collect(plan,model,out,case,setting,'new v27 independent C0 fixed5000 exposed development')
    from v21.evaluation.common import selected_plan as reference_plan
    old=reference_plan();assert old['cases']==plan['cases']
    for row in read(REFERENCES)['records']:
        assert sha(row['metadata'])==row['metadata_sha256']
        model=next(m for m in old['models'] if m['mode']==row['mode']);case=next(c for c in old['cases'] if c['case_id']==row['case_id'])
        setting={'background_aug':'old_aug','uniform_memory':'old_memory'}[row['setting']]
        collect(old,model,Path(row['metadata']).parents[2],case,setting,'read-only reused v21 frozen-base reference')
    assert len(rows)==len(values)==160
    pairs=[]
    contrasts=[('full_aug','full_memory'),('old_aug','full_aug'),('old_memory','full_memory'),('old_aug','full_memory')]
    for control,method in contrasts:
        for case in plan['cases']:
            pairs.append(dict(paired(values[control,case['case_id']],values[method,case['case_id']],case,control),method=method,training_seed=0))
    def member(row,group):return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    rates=[];differences=[]
    for setting in ORDER:
        for group in GROUPS:
            part=[r for r in rows if r['setting']==setting and member(r,group)];assert len(part)==(30 if group=='OOD' else 10)
            n=sum(r['success'] for r in part);rates.append(dict(setting=setting,group=group,successes=n,trials=len(part),rate=n/len(part)))
    for control,method in contrasts:
        for group in GROUPS:
            part=[r for r in pairs if r['control']==control and r['method']==method and member(r,group)]
            delta=[sum(int(r['method_success'])-int(r['control_success']) for r in part if r['task_index']==t) for t in range(10)]
            differences.append(dict(control=control,method=method,group=group,cases=len(part),
                difference_pp=100*sum(delta)/len(part),gains=[r['case_id'] for r in part if r['comparison']=='gain'],
                losses=[r['case_id'] for r in part if r['comparison']=='loss'],net_positive_tasks=[i for i,d in enumerate(delta) if d>0],
                net_negative_tasks=[i for i,d in enumerate(delta) if d<0]))
    ood=next(d for d in differences if d['control']=='full_aug' and d['method']=='full_memory' and d['group']=='OOD')
    clean=next(d for d in differences if d['control']=='full_aug' and d['method']=='full_memory' and d['group']=='Clean')
    rule=source['comparison_priority'];net=len(ood['gains'])-len(ood['losses'])
    priority=dict(rule=rule,actual_net_OOD_gains=net,actual_net_positive_tasks=len(ood['net_positive_tasks']),
        clean_difference_pp=clean['difference_pp'],passed=net>=rule['minimum_net_OOD_gains'] and len(ood['net_positive_tasks'])>=rule['minimum_net_positive_tasks'] and clean['difference_pp']>=0)
    qualification=read(BASE/'evidence/qualification_submission.json')
    allocated=[j['GPU_job'] for j in qualification['GPU_jobs']]
    allocated+=list(read(BASE/'evidence/full_submission.json')['GPU_jobs'].values())
    for job in allocated:
        item=account(job);assert item['state']=='COMPLETED' and item['exit_code']=='0:0';cost.append(item)
    
    for job in training['prior_GPU_setup_failures']['GPU_jobs']:
        item=account(job);assert item['state']=='FAILED' and item['allocated_GPU_seconds']==200;cost.append(item)
    assert len(cost)==len({r['job_id'] for r in cost})==16
    for name,content in [('by_case.csv',rows),('paired_cases.csv',pairs),('success_rates.csv',rates),('paired_differences.csv',differences),('inference_per_shard.csv',latencies)]:write_csv(EV/name,content)
    result=dict(status='completed80_new_plus80_reused_exposed_development',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),training_plan_sha256=plan['identity_sha256'],
        evaluation_source_sha256=source['identity_sha256'],new_valid_trials=80,reused_valid_trials=80,
        summary=rates,paired_differences=differences,primary_replication_priority=priority,
        no_automatic_replication_or_extension=True,actual_full_parameter_restore_per_shard=restores,
        model_cohort_GPU_accounting=cost,model_cohort_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in cost),
        old_reference_GPU_cost_recharged=False,valid_infrastructure_errors=0,
        new_policy_failures=sum(not r['success'] for r in rows if r['setting'] in ORDER[2:]),
        metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows},formal_or_reserved=False,
        online_external_teacher=False,human_reviews=0,AI_image_review='not yet performed',goal_achieved=False,
        limits='Adaptive exposed development, one training seed,40 shared cases/10 task-init groups per policy. Not full LIBERO-Plus or new formal testing. Starts and RNG rules paired; subsequent trajectories diverge. All real520 failures retained. Primary alignment contrast matches full-action trainability; comparisons to old arms change freeze range/optimizer state representation, not a single alignment-loss effect.')
    with (EV/'summary.json').open('x') as f:json.dump(result,f,indent=2)
    lines=['# v27: matched full native action adaptation','',result['limits'],'',
        '| Setting | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for setting,label in zip(ORDER,LABELS):
        part=[next(r for r in rates if r['setting']==setting and r['group']==g) for g in GROUPS]
        lines.append('| '+label+' | '+' | '.join(f"{r['successes']}/{r['trials']} ({100*r['rate']:.1f}%)" for r in part)+' |')
    lines+=['','Primary predeclared priority: '+json.dumps(priority),
        '',f"Actual new model-cohort GPU seconds: {result['model_cohort_GPU_seconds']}; read-only references not charged again.",
        '','All paired gains and losses remain in paired_cases.csv. No success is inferred from training loss. C0 previously saw libero_all; project post-training only LIBERO-10. Original formal/reserved data untouched.']
    with (EV/'report.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(dict(status=result['status'],summary=rates,priority=priority,GPU_seconds=result['model_cohort_GPU_seconds']),flush=True)


if __name__=='__main__':main()
