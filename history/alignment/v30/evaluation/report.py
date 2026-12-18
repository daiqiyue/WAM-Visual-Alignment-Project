"""Strict120 rows:40 new +80 immutable controls, all paired gains/losses and real cost."""
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v16.evaluation.report import account
from .common import EV, ROOT,BASE,HERE,ORDER,LABELS,GROUPS,MODE,read,sha,selected_plan,source_gate,shard_out


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    assert not (EV/'summary.json').exists()
    plan=selected_plan();_,_,source=source_gate();model=plan['models'][0]
    jobs=read(EV/'jobs.json')['jobs'];refs=read(EV/'references.json')
    rows,values,latency,costs,restores=[],{},[],[],[]
    mapping={r['case_id']:r for r in read(ROOT/'alignment/v18/post_analysis_revision1/case_mapping.json')['cases']}
    def collect(selected,spec,out,case,setting,origin):
        row,value=audit_case(selected,spec,out,case)
        info=mapping[case['case_id']]
        row.update(setting=setting,training_seed=0,source=origin,
            perturbation_suffix=info['perturbation_suffix'],benchmark_difficulty_level=info['benchmark_difficulty_level'],
            optical_family=info['optical_family'],optical_severity=info['optical_severity'])
        assert (setting,case['case_id']) not in values
        rows.append(row);values[setting,case['case_id']]=value
    for shard in range(4):
        job=account(jobs[str(shard)]['GPU']);assert job['state']=='COMPLETED' and job['exit_code']=='0:0'
        costs.append(job);out=shard_out(shard);status=read(out/'status.json')
        assert status['status']=='completed' and status['completed_trials']==status['planned_trials']==len(status['results'])==10
        assert {r['case_id'] for r in status['results']}==set(source['shards'][shard]['case_ids'])
        restore=read(out/'checkpoint_restore_exact.json')
        assert restore['passed'] and restore['tensors']==336 and restore['all_parameters_exact']
        assert restore['strict_original_initialization_and_sources'] and restore['no_added_online_teacher_or_projector']
        restores.append(dict(shard=shard,**restore))
        timing=status['neural_chunk_latency_seconds']
        latency.append(dict(setting=MODE,shard=shard,GPU_job=job['job_id'],
            median_native_chunk_seconds=timing['median'],measured_chunks=timing['count'],
            parent_policy_peak_allocated_bytes=status['parent_policy_peak_allocated_bytes'],scope=timing['scope'],
            pooled_median='unavailable; raw per-chunk timings not stored',online_external_teacher=False))
        for case in plan['cases']:
            if case['case_id'] not in source['shards'][shard]['case_ids']:continue
            guard=read(out/case['suite']/case['case_id']/'canonical_start_guard.json')
            assert guard['passed'] and guard['before_first_policy_action'] and guard['initial_physics_exact'] and guard['first_input_exact']
            assert guard['policy_calls_before']==guard['RNG_operations']==0 and not guard['policy_outcome_consulted']
            collect(plan,model,out,case,MODE,'new v30 independent C0 fixed5000; exposed development only')
    from v21.evaluation.common import selected_plan as reference_plan
    old=reference_plan();assert old['cases']==plan['cases']
    for record in refs['records']:
        assert sha(record['metadata'])==record['metadata_sha256']
        spec=next(m for m in old['models'] if m['mode']==record['mode'])
        case=next(c for c in old['cases'] if c['case_id']==record['case_id'])
        collect(old,spec,Path(record['metadata']).parents[2],case,record['setting'],
                'read-only reused v21 canonical fixed5000; original metadata route, not a new rollout')
    assert len(rows)==len(values)==120
    pairs=[]
    for control in ORDER[:2]:
        for case in plan['cases']:
            pairs.append(dict(paired(values[control,case['case_id']],values[MODE,case['case_id']],case,control),
                              method=MODE,training_seed=0))
    def member(row,group):
        return row['suite']=='plus' if group=='OOD' else row['category']==plan['category_display_map'][group]
    rates,differences=[],[]
    rng=np.random.default_rng(source['task_bootstrap']['seed'])
    draws=rng.integers(0,10,(source['task_bootstrap']['repeats'],10))
    for setting in ORDER:
        for group in GROUPS:
            part=[r for r in rows if r['setting']==setting and member(r,group)]
            assert len(part)==(30 if group=='OOD' else 10)
            n=sum(r['success'] for r in part)
            rates.append(dict(setting=setting,group=group,successes=n,trials=len(part),rate=n/len(part)))
    for control in ORDER[:2]:
        for group in GROUPS:
            part=[p for p in pairs if p['control']==control and member(p,group)]
            delta=np.array([sum(int(p['method_success'])-int(p['control_success']) for p in part if p['task_index']==t) for t in range(10)])
            den=np.array([sum(p['task_index']==t for p in part) for t in range(10)]);assert np.all(den>0)
            samples=100*delta[draws].sum(1)/den[draws].sum(1)
            differences.append(dict(control=control,method=MODE,group=group,cases=len(part),
                difference_pp=float(100*delta.sum()/den.sum()),
                descriptive_task_percentile2p5_pp=float(np.percentile(samples,2.5)),descriptive_task_percentile97p5_pp=float(np.percentile(samples,97.5)),
                gains=[p['case_id'] for p in part if p['comparison']=='gain'],losses=[p['case_id'] for p in part if p['comparison']=='loss'],
                net_positive_tasks=np.flatnonzero(delta>0).tolist(),net_negative_tasks=np.flatnonzero(delta<0).tolist()))
    priority=[]
    for control,key in [('background_aug','vs_new_aug'),('uniform_memory','vs_new_uniform_Memory')]:
        rule=source['comparison_priority'][key]
        ood=next(d for d in differences if d['control']==control and d['group']=='OOD')
        clean=next(d for d in differences if d['control']==control and d['group']=='Clean')
        net=len(ood['gains'])-len(ood['losses'])
        passed=net>=rule['minimum_net_OOD_gains'] and len(ood['net_positive_tasks'])>=rule['minimum_net_positive_tasks'] and clean['difference_pp']>=0
        priority.append(dict(comparison=key,rule=rule,actual_net_OOD_successes=net,
            actual_net_positive_tasks=len(ood['net_positive_tasks']),clean_difference_pp=clean['difference_pp'],passed=passed))
    for job in [read(BASE/'evidence/qualification_submission.json')['GPU_job'],read(BASE/'evidence/full_submission.json')['GPU_job']]:
        item=account(job);assert item['state']=='COMPLETED' and item['exit_code']=='0:0';costs.append(item)
    assert len(costs)==len({r['job_id'] for r in costs})==6
    mechanism=account(read(BASE/'evidence/mechanism_admission.json')['GPU_job'])
    assert mechanism['state']=='COMPLETED' and mechanism['exit_code']=='0:0'
    assert mechanism['job_id'] not in {r['job_id'] for r in costs}
    for name,content in [('by_case.csv',rows),('paired_cases.csv',pairs),('success_rates.csv',rates),
                         ('paired_differences.csv',differences),('inference_per_shard.csv',latency)]:write_csv(EV/name,content)
    result=dict(status='completed40_new_plus80_reused_exposed_development',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=plan['identity_sha256'],
        evaluation_source_sha256=source['identity_sha256'],new_valid_trials=40,reused_valid_trials=80,training_seed=0,
        independent_task_init_groups=10,summary=rates,paired_differences=differences,
        frozen_replication_priority_checks=priority,replication_priority=next(p['passed'] for p in priority if p['comparison']==source['primary_comparison_key']),
        primary_comparison=source['primary_comparison_key'], secondary_comparison_is_descriptive=True,
        no_automatic_replication_or_extension=True,actual336_tensor_restore_per_shard=restores,
        all40_pre_action_canonical_guards_passed=True,new_model_cohort_GPU_accounting=costs,
        model_cohort_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs),
        mechanism_and_calibration_GPU_accounting=mechanism,
        total_v30_GPU_seconds_including_mechanism=sum(r['allocated_GPU_seconds'] for r in costs)+mechanism['allocated_GPU_seconds'],
        cost_scope='One two-phase smoke once, one new fixed5000, four new evaluation jobs; old80 controls never recharged; supplemental validation separate',
        new_policy_failures=sum(not r['success'] for r in rows if r['setting']==MODE),
        valid_infrastructure_errors=0,online_external_teacher=False,formal_or_reserved=False,goal_achieved=False,
        human_reviews=0,AI_image_review='not yet performed',metadata_sha256={r['metadata']:sha(r['metadata']) for r in rows},
        limits='One adaptive development seed,40 exposed cases per setting/10 task-init groups, LIBERO10/Long three-visual-family subset, not full LIBERO-Plus. '
               'Task ranges descriptive, not calibrated significance. Same start and RNG rules, subsequent physical trajectories diverge. '
               'No checkpoint/case selection and every real520 failure retained; New auxiliary target adds four clean and four differentiable perturbed native action-sampling forwards during training; no extra sampler at inference. Different target, gradient paths, calibrated units/weight and compute preclude a pure loss-location or visual-only causal claim.')
    with (EV/'summary.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    lines=['# v30：原生采样动作一致性固定开发对照','',result['limits'],'',
           '| Setting | Clean | OOD | Light | Background | Sensor |','|---|---:|---:|---:|---:|---:|']
    for setting,label in zip(ORDER,LABELS):
        part=[next(r for r in rates if r['setting']==setting and r['group']==g) for g in GROUPS]
        lines.append('| '+label+' | '+' | '.join(f"{r['successes']}/{r['trials']} ({100*r['rate']:.1f}%)" for r in part)+' |')
    lines+=['','逐案例增损与描述性任务区间：','',json.dumps(differences,ensure_ascii=False,indent=2),
        '','预先冻结的复核优先规则：','',json.dumps(priority,ensure_ascii=False,indent=2),
        '',f"本轮模型cohort实际分配GPU秒：{result['model_cohort_GPU_seconds']}；机制/标定另计{mechanism['allocated_GPU_seconds']}秒；合计{result['total_v30_GPU_seconds_including_mechanism']}秒；旧80条参考不重计。",
        '','成功率才是控制结果；对齐loss下降不等于OOD提升。通过优先规则也不等于普遍收益或目标完成。',
        '','主筛选只看相对匹配增强基线的预定规则；Uniform Memory作为第二描述性比较。通过筛选不等于正式验证或目标完成。',
        '','原native动作expert保留，只训练相同video/action LoRA与八层readers；新辅助梯度仅进入video LoRA/readers；action LoRA仍由主动作FM训练。路由差异不等于已证明语义因果。不是从零动作头或原论文完整复现。',
        'C0之前见过libero_all；本项目后训练仅LIBERO-10。v3final与140预留未使用。']
    with (EV/'report.md').open('x') as stream:stream.write('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['metadata_sha256','actual336_tensor_restore_per_shard']},indent=2))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        failure=dict(status='failed_not_a_control_result',CPU_job=os.environ.get('SLURM_JOB_ID'),error=repr(exc),
                     new_success_rate=None,actual_rollout_count='consult individual shard records',formal_or_reserved=False)
        with (EV/('failed_report_'+str(os.environ.get('SLURM_JOB_ID'))+'.json')).open('x') as stream:json.dump(failure,stream,indent=2)
        raise
