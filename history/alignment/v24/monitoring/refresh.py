"""Record actual allocation/artifact progress without CUDA or submitting work."""
import datetime
import json
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def refresh():
    plan=read(HERE/'plan.json');submission=read(HERE/'jobs/smoke_submission.json') or {}
    full=read(HERE/'jobs/full_submission.json') or {}
    dispatch=read(HERE/'evaluation/dispatch_jobs.json') or {}
    evaluation=read(HERE/'evaluation/jobs.json') or {}
    curves=(read(HERE/'monitoring/curves_plan_readable_revision1.json')
            or read(HERE/'monitoring/curves_plan.json') or {})
    analysis_submission=read(HERE/'analysis/submission.json') or {}
    analysis_jobs=read(HERE/'analysis/control_jobs.json') or {}
    partial_curve_submission=read(HERE/'monitoring/partial_curves/submission.json') or {}
    partial_layout_submission=read(HERE/'monitoring/partial_curves_layout1/submission.json') or {}
    recovery_submission=read(HERE/'recovery1/evidence/full_submission.json') or {}
    recovery_plan=read(HERE/'recovery1/evidence/plan.json') or {}
    recovery_followups=read(HERE/'recovery1/evidence/followup_submission.json') or {}
    superseded=set()
    if recovery_submission:
        superseded={str(v) for p in [full,dispatch,analysis_submission,curves] for k,v in p.items()
                    if k in ['GPU_full','CPU_full_admission','CPU_dispatch','CPU_plot_job'] and v is not None}
    ids=list(dict.fromkeys(str(v) for p in [submission,full,dispatch,curves,analysis_submission] for k,v in p.items()
                          if v is not None and k in ['CPU_preflight','GPU_smoke','CPU_admission','GPU_full',
                          'CPU_full_admission','CPU_evaluation_preflight','CPU_dispatch','CPU_plot_job','CPU_prepare']))
    for key,value in evaluation.get('jobs',{}).items():
        if isinstance(value,dict):ids.extend(str(v) for v in value.values())
        else:ids.append(str(value))
    ids.extend(str(v) for v in analysis_jobs.get('jobs',{}).values())
    if partial_curve_submission.get('CPU_job'):ids.append(str(partial_curve_submission['CPU_job']))
    if partial_layout_submission.get('CPU_job'):ids.append(str(partial_layout_submission['CPU_job']))
    for p in [recovery_submission,recovery_followups]:
        for k,v in p.items():
            if k in ['GPU_full','CPU_full_admission','CPU_evaluation_dispatch','CPU_analysis_dispatch','CPU_curves','CPU_execution_preflight'] and v is not None:ids.append(str(v))
    if recovery_plan.get('CPU_job'):ids.append(str(recovery_plan['CPU_job']))
    ids=list(dict.fromkeys(ids))
    jobs={}
    if ids:
        raw=subprocess.check_output(['sacct','-n','-P','-j',','.join(ids),
             '--format=JobID,State,ElapsedRaw,ExitCode'],text=True,timeout=25)
        for line in raw.splitlines():
            row=line.split('|')
            if row[0] in ids:
                jobs[row[0]]=dict(state=row[1],elapsed_seconds=int(row[2]),exit_code=row[3])
    phases={}
    if plan:
        for phase,label in plan['labels'].items():
            out=HERE/'outputs'/label/'native_official_memory/seed0'
            status=read(out/'status.json') or {}
            metrics={};points=[]
            curve=out/'validation_curve.jsonl'
            if curve.is_file():
                for line in curve.read_text().splitlines():
                    row=json.loads(line);points.append(row['step'])
                    metrics={k:v for k,v in row.items() if k=='step' or k.startswith('mean_')}
            phases[phase]=dict(state=status.get('status','not_run'),GPU_job=status.get('job_id'),
                updates_completed=status.get('updates_completed',0),planned_updates=plan['updates'][phase],
                validation_points=points,latest_validation=metrics,
                resume_test=status.get('resume_test'),error=status.get('error'))
    recovery_status={}
    if recovery_plan:
        out=HERE/'recovery1/outputs'/recovery_plan['output_label']/'native_official_memory/seed0'
        recovery_status=read(out/'status.json') or {}
        points=[]
        if (out/'validation_curve.jsonl').is_file():
            points=[json.loads(line)['step'] for line in (out/'validation_curve.jsonl').read_text().splitlines()]
        phases['recovery_full']=dict(state=recovery_status.get('status','queued_or_loading'),
            GPU_job=recovery_submission.get('GPU_full'),updates_completed=recovery_status.get('updates_completed',0),
            saved_anchor_step=2750,planned_updates=5000,validation_points=points,
            cold_anchor_restored=(out/'restored_anchor_exact.json').is_file(),
            replayed_logged_updates=recovery_status.get('recovery_replayed_logged_updates',0),
            planned_exact_replay_updates=recovery_plan['original_complete_logged_updates']-2750,
            resume_test=recovery_status.get('resume_test'),error=recovery_status.get('error'))
    CPU=read(HERE/'CPU_qualification.json');smoke=read(HERE/'smoke_admission.json');review=read(HERE/'smoke_review_decision.json')
    admission=read(HERE/'full_admission.json')
    admission_job=str(admission['CPU_job']) if admission else None
    full_CPU_admitted=bool(admission and admission['passed']
        and jobs.get(admission_job,{}).get('state')=='COMPLETED'
        and jobs[admission_job]['exit_code']=='0:0')
    stage='CPU_qualification_running_or_queued'
    if CPU:stage='GPU_smoke_running_or_queued'
    if smoke:stage='smoke_CPU_admitted_awaiting_actual_review'
    if review and review.get('allow_fixed5000'):stage='smoke_review_passed_full_not_started'
    if full:stage='full5000_running_or_queued'
    if recovery_submission:
        stage='recovery_from2750_running_or_queued'
        if recovery_status and recovery_status.get('updates_completed',0)<2750:stage='recovery_C0_loading_and_initial_validation'
        if recovery_status.get('updates_completed',0)>=2750:stage='recovery_training_running'
        if recovery_status.get('status')=='completed':stage='recovery_GPU_tests_complete_waiting_CPU_terminal_admission'
    if full_CPU_admitted:stage='full5000_CPU_admitted_closed_loop_not_run'
    evaluation_summary=read(HERE/'evaluation/summary.json')
    trials=0
    if evaluation:
        stage='development40_running_or_queued'
        for shard in range(4):
            out=HERE/'outputs/sharded_eval5000_attempt0/native_official_memory/seed0'/f'shard{shard:02d}'
            state=read(out/'status.json') or {};trials+=state.get('completed_trials',0)
    eval_report_job=str(evaluation_summary['CPU_job']) if evaluation_summary else None
    evaluation_admitted=bool(evaluation_summary and jobs.get(eval_report_job,{}).get('state')=='COMPLETED'
                             and jobs[eval_report_job]['exit_code']=='0:0')
    if evaluation_admitted:stage='development40_completed_CPU_admitted_AI_review_not_run'
    full_curve_review=read(HERE/'recovery1/evidence'/f"curves_CPU_{recovery_followups.get('CPU_curves')}"/'AI_image_review.json') or {}
    frame_review=read(HERE/'analysis/AI_frame_review.json') or {}
    control_review=read(HERE/'analysis/AI_control_plot_review.json') or {}
    reviewed=bool(frame_review.get('all40_three_model_sheets_AI_viewed')
        and control_review.get('all_two_pngs_AI_viewed')
        and full_curve_review.get('state')=='all_three_actual_PNGs_AI_viewed'
        and all(jobs.get(str(j),{}).get('state')=='COMPLETED' and jobs[str(j)]['exit_code']=='0:0'
                for j in [frame_review.get('CPU_job'),control_review.get('CPU_job'),full_curve_review.get('CPU_job')]))
    if evaluation_admitted and reviewed:
        stage=('completed_replication_priority_all_required_reviews_done' if evaluation_summary['replication_priority']
               else 'completed_negative_all_required_reviews_done')
    failures=[dict(job=k,**v) for k,v in jobs.items() if k not in superseded and v['state'] in ['FAILED','OUT_OF_MEMORY','TIMEOUT','CANCELLED','NODE_FAIL']]
    if failures:stage='requires_failure_investigation'
    value=dict(checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,
        plan_sha256=plan['identity_sha256'] if plan else None,jobs=jobs,phases=phases,
        historical_superseded_jobs={k:v for k,v in jobs.items() if k in superseded},
        recovery_submission=recovery_submission,recovery_followups=recovery_followups,
        original_hard_quota_failure_preserved=bool(recovery_plan),
        CPU_correctness_passed=bool(CPU and CPU['passed']),smoke_CPU_admitted=bool(smoke and smoke['passed']),
        full5000_CPU_admitted=full_CPU_admitted,
        new_rollouts_completed_before_CPU_admission=trials,
        new_valid_closed_loop_rollouts=evaluation_summary['new_valid_trials'] if evaluation_admitted else 0,
        new_success_rates=evaluation_summary['summary'] if evaluation_admitted else None,
        CPU_evaluation_preflight_passed=bool(read(HERE/'evaluation/CPU_preflight.json')),
        evaluation_dispatch_submission=dispatch,evaluation_GPU_jobs_submitted=bool(evaluation),
        completed_smoke_GPU_seconds=smoke['allocated_GPU_seconds'] if smoke else None,
        CPU_curve_job=recovery_followups.get('CPU_curves',curves.get('CPU_plot_job')),CPU_curve_outputs_exist=(HERE/'monitoring/curves_summary.json').is_file(),
        CPU_full_curve_three_PNGs_AI_viewed=bool(read(HERE/'recovery1/evidence'/f"curves_CPU_{recovery_followups.get('CPU_curves')}"/'AI_image_review.json')),
        all_required_AI_reviews_done=reviewed,
        current_branch_replication_priority=evaluation_summary['replication_priority'] if evaluation_admitted else None,
        new_model_cohort_GPU_seconds=evaluation_summary['model_cohort_GPU_seconds'] if evaluation_admitted else None,
        CPU_all40_presentation_plan_qualified=bool(read(HERE/'analysis/CPU_preflight.json')),
        CPU_all40_presentation_submission=analysis_submission,
        CPU_control_plots_exist=(HERE/'analysis/control_plots.json').is_file(),
        CPU_all40_video_sheets_exist=(HERE/'analysis/videos_summary.json').is_file(),
        CPU_partial_curve_job=partial_curve_submission.get('CPU_job'),
        CPU_partial_curve_outputs_exist=(HERE/'monitoring/partial_curves'/f"completed_{partial_curve_submission.get('CPU_job')}.json").is_file(),
        CPU_partial_curve_axis_revision=partial_layout_submission.get('CPU_job'),
        CPU_partial_original_three_PNGs_AI_viewed=bool(read(HERE/'monitoring'/f"partial_curves_CPU_{partial_curve_submission.get('CPU_job')}"/'AI_image_review.json')),
        CPU_partial_corrected_training_PNG_AI_viewed=bool(read(HERE/'monitoring/partial_curves_layout1/AI_image_review.json')),
        historical_CPU_plot_job_replaced=curves.get('original_CPU_plot_job'),
        historical_CPU_plot_job_replacement_reason=curves.get('reason'),
        GPU_hour_soft_cap=None,formal_or_reserved=False,goal_achieved=False)
    path=HERE/'current_state.json';path.write_text(json.dumps(value,indent=2)+'\n')
    (HERE/'STATUS.md').write_text('# v24实际状态\n\n'+
        f"更新UTC：{value['checked_UTC']}；阶段：`{stage}`。\n\n"+
        f"CPU正确性通过：{value['CPU_correctness_passed']}；smoke终审：{value['smoke_CPU_admitted']}；5,000训练终审：{value['full5000_CPU_admitted']}。新增终审闭环{value['new_valid_closed_loop_rollouts']}；原始完成但尚未终审{trials}条；未终审前成功率为空。完整三张曲线已AI查看：{value['CPU_full_curve_three_PNGs_AI_viewed']}。\n\n"+
        '\n'.join(f"- {k}: {v['state']}，{v['updates_completed']}/{v['planned_updates']}更新，已测验证点{v['validation_points']}。" for k,v in phases.items())+
        ('\n\n原GPU6933988因个人scratch300GB硬配额EDQUOT失败（5100 GPU秒），后续依赖取消；失败日志／2958条完整更新及全部原checkpoint保留。恢复锚点为2750，完整336参数／optimizer／RNG／coverage经CPU资格通过。新恢复作业与旧失败分开显示，重算208更新必须逐项精确匹配；方法、案例、预算步数不变。结果／stdout写共享盘，主代码与环境保持personal。\n' if recovery_submission else '')+
        '\n\n首次CPU预检6933511因读取旧报告字段名失败（7秒、0 GPU），已记录并修正；6933541实际CPU资格通过。旧v23／v3／v4结果不覆盖。新GPU作业按实际Slurm状态记录，不把排队当完成。\n\n'+
        '唯一新增项：相同noisy action／时间下的原生动作速度一致性。固定系数0.5，保留均匀Memory0.1、原动作／视频FM及336训练张量。不是新动作头或原论文完整复现。\n\n'+
        '作业与依赖：'+json.dumps(jobs,ensure_ascii=False)+'。'+
        ('40条新增开发评测和80条旧参考已实际终审；当前分支扩seed优先门槛：'+str(value['current_branch_replication_priority'])+'。所有必需AI审阅完成：'+str(reviewed)+'。整体目标仍未达到，见completed_findings.md。\n\n'
         if evaluation_admitted else '40条开发评测按依赖运行；提交或排队不算完成，未通过终审的原始计数单列。\n\n')+
        '已取消GPU小时软预算，实际账户／分区／QOS／容量限制仍适用。checkpoint及资产在共享课程盘。完整计划见README和plan.json；源代码锁定后不静默修改。\n')
    return value


if __name__=='__main__':
    v=refresh();print(json.dumps({k:v[k] for k in ['checked_UTC','stage','jobs','CPU_correctness_passed','smoke_CPU_admitted','full5000_CPU_admitted','goal_achieved']},indent=2))
