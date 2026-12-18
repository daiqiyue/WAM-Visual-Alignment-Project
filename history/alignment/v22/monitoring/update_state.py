"""Mutable truthful entry points; source/model/evaluation contracts read-only."""
import datetime
import json
from pathlib import Path
import shutil
import subprocess
from v21.common import ROOT, read
from v22.common import HERE


def main():
    now=datetime.datetime.now(datetime.timezone.utc)
    jobs=read(HERE/'smoke_jobs.json')
    full_jobs=read(HERE/'full/jobs.json') if (HERE/'full/jobs.json').exists() else None
    all_jobs=dict(jobs,**(full_jobs or {}))
    queue=read(HERE/'evaluation/queue.json') if (HERE/'evaluation/queue.json').exists() else None
    if queue:
        all_jobs.update({k:v for k,v in queue.items() if k.startswith('CPU')})
    evaluation_jobs=read(HERE/'evaluation/jobs.json') if (HERE/'evaluation/jobs.json').exists() else None
    if evaluation_jobs:
        for shard,row in evaluation_jobs['jobs'].items():
            if isinstance(row,dict):all_jobs['GPU_evaluation_'+shard]=row['GPU']
            elif shard.startswith('CPU'):all_jobs[shard]=row
    validation_queue=read(HERE/'validation71/queue.json') if (HERE/'validation71/queue.json').exists() else None
    if validation_queue:
        all_jobs.update({'CPU_validation_'+k:v for k,v in validation_queue.items() if k.startswith('CPU')})
    validation_jobs=read(HERE/'validation71/jobs.json') if (HERE/'validation71/jobs.json').exists() else None
    if validation_jobs:
        all_jobs.update({'GPU_validation142':validation_jobs['GPU_job'],
                        'CPU_validation142_admission':validation_jobs.get('CPU_admission')})
    analysis_queue=read(HERE/'analysis/queue.json') if (HERE/'analysis/queue.json').exists() else None
    if analysis_queue:
        all_jobs['CPU_analysis_qualification']=analysis_queue['CPU_preflight']
        for kind,row in analysis_queue.get('dispatch',{}).items():all_jobs['CPU_analysis_dispatch_'+kind]=row['CPU_job']
    analysis_jobs={}
    for kind in ['control','validation']:
        path=HERE/'analysis'/(kind+'_jobs.json')
        if path.exists():
            record=read(path);analysis_jobs[kind]=record
            for module,job in record['jobs'].items():all_jobs['CPU_analysis_'+module]=job
    input_job_path=HERE/'monitoring/cross_suite_wrist_job.json'
    input_job=read(input_job_path) if input_job_path.exists() else None
    if input_job:all_jobs['CPU_input_comparability']=input_job['CPU_job']
    curves_jobs=[]
    for name in ['curves_submission_1.json','curves_submission_1000.json','final_curves_submission.json']:
        path=HERE/'monitoring'/name
        if path.exists():
            record=read(path);curves_jobs.append(record['CPU_job']);all_jobs['CPU_curves_'+name]=record['CPU_job']
    ids=sorted(set(v for k,v in all_jobs.items() if k.startswith(('CPU','GPU')) and isinstance(v,str) and v.isdigit()))
    raw=subprocess.check_output(['sacct','-n','-P','-j',','.join(ids),'--format=JobID,State,ElapsedRaw,ExitCode'],text=True)
    accounts={}
    for line in raw.splitlines():
        f=line.split('|')
        if f[0] in ids:accounts[f[0]]=dict(state=f[1],elapsed_seconds=int(f[2]),exit_code=f[3])
    plan=read(HERE/'plan.json') if (HERE/'plan.json').exists() else None
    qual=read(HERE/'CPU_qualification.json') if (HERE/'CPU_qualification.json').exists() else None
    admitted=read(HERE/'smoke_admission.json') if (HERE/'smoke_admission.json').exists() else None
    qualified=bool(qual and qual['passed'] and accounts.get(qual['CPU_job'],{}).get('state')=='COMPLETED')
    smoke_complete=bool(admitted and admitted['passed'] and accounts.get(admitted['CPU_job'],{}).get('state')=='COMPLETED')
    full_status_path=HERE/'outputs/action_gradient_weighted5000_attempt0/native_official_memory/seed0/status.json'
    full_status=read(full_status_path) if full_status_path.exists() else None
    full_updates_path=full_status_path.parent/'updates.jsonl'
    full_text=full_updates_path.read_text() if full_updates_path.exists() else ''
    full_lines=full_text.splitlines() if full_text.endswith('\n') else full_text.splitlines()[:-1]
    full_updates=len(full_lines)
    coverage_path=HERE/'monitoring/coverage_actual2000.json'
    actual_coverage=read(coverage_path) if coverage_path.exists() else None
    milestone_path=HERE/'monitoring/milestone2500.json'
    milestone2500=read(milestone_path) if milestone_path.exists() else None
    milestone3500_path=HERE/'monitoring/milestone3500.json'
    milestone3500=read(milestone3500_path) if milestone3500_path.exists() else None
    full_admission=read(HERE/'full/admission.json') if (HERE/'full/admission.json').exists() else None
    full_complete=bool(full_admission and full_admission['passed'] and accounts.get(full_admission['CPU_job'],{}).get('state')=='COMPLETED')
    eval_qualification=read(HERE/'evaluation/CPU_preflight.json') if (HERE/'evaluation/CPU_preflight.json').exists() else None
    eval_qualified=bool(eval_qualification and eval_qualification['passed'] and accounts.get(eval_qualification['CPU_job'],{}).get('state')=='COMPLETED')
    evaluation_summary=read(HERE/'evaluation/summary.json') if (HERE/'evaluation/summary.json').exists() else None
    evaluation_complete=bool(evaluation_summary and accounts.get(evaluation_summary['CPU_job'],{}).get('state')=='COMPLETED')
    validation_qualification=read(HERE/'validation71/CPU_preflight.json') if (HERE/'validation71/CPU_preflight.json').exists() else None
    validation_qualified=bool(validation_qualification and validation_qualification['passed'] and accounts.get(validation_qualification['CPU_job'],{}).get('state')=='COMPLETED')
    validation_admission=read(HERE/'validation71/admission.json') if (HERE/'validation71/admission.json').exists() else None
    validation_complete=bool(validation_admission and validation_admission['passed'] and accounts.get(validation_admission['CPU_job'],{}).get('state')=='COMPLETED')
    analysis_qualification=read(HERE/'analysis/CPU_preflight.json') if (HERE/'analysis/CPU_preflight.json').exists() else None
    analysis_qualified=bool(analysis_qualification and analysis_qualification['passed'] and accounts.get(analysis_qualification['CPU_job'],{}).get('state')=='COMPLETED')
    analysis_outputs={}
    for name in ['control_plots.json','videos_summary.json','validation_plots.json']:
        path=HERE/'analysis'/name
        if path.exists():
            record=read(path)
            if accounts.get(record['CPU_job'],{}).get('state')=='COMPLETED':analysis_outputs[name]=str(path)
    input_summary_path=HERE/'monitoring/cross_suite_wrist_outputs/summary.json'
    input_review_path=HERE/'monitoring/cross_suite_wrist_outputs/AI_image_review.json'
    input_completed=bool(input_job and accounts.get(input_job['CPU_job'],{}).get('state')=='COMPLETED' and input_summary_path.exists() and input_review_path.exists() and read(input_review_path)['all10cases_visually_inspected'])
    curve_snapshots=[]
    for job in curves_jobs:
        path=HERE/'monitoring'/f'curves_CPU_{job}'/'summary.json'
        if path.exists() and accounts.get(job,{}).get('state')=='COMPLETED':curve_snapshots.append(str(path))
    completed_trials=0
    for shard in range(4):
        path=HERE/'outputs/sharded_eval5000_attempt0/native_official_memory/seed0'/f'shard{shard:02d}'/'status.json'
        if path.exists():completed_trials+=read(path).get('completed_trials',0)
    state=('smoke_completed_admitted_requires_actual_review' if smoke_complete else
           'smoke_failed_requires_error_diagnosis' if accounts.get(jobs['GPU_smoke'],{}).get('state')=='FAILED' else
           'smoke_running' if accounts.get(jobs['GPU_smoke'],{}).get('state')=='RUNNING' else
           'CPU_qualified_smoke_queued' if qualified else 'CPU_qualification_running_or_queued')
    if full_jobs:
        full_job=accounts.get(full_jobs['GPU_full'],{})
        state=('full5000_completed_admitted_control_not_run' if full_complete else
               'full5000_failed_requires_actual_error_diagnosis' if full_job.get('state') in ['FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'] else
               'full5000_running' if full_job.get('state')=='RUNNING' else
               'full5000_GPU_completed_CPU_admission_pending' if full_job.get('state')=='COMPLETED' else
               'smoke_admitted_independent_full5000_queued')
    if evaluation_jobs and full_complete:
        state=('development40_completed_strict_CPU_audit_passed' if evaluation_complete else
               'development40_rollouts_completed_CPU_audit_pending' if completed_trials==40 else
               'development40_failed_requires_infrastructure_diagnosis' if any(accounts.get(v.get('GPU'),{}).get('state') in ['FAILED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'] for v in evaluation_jobs['jobs'].values() if isinstance(v,dict)) else
               'development40_running_or_queued')
    old=read(ROOT/'alignment/v21/completed_findings.json')
    value=dict(state=state,checked_UTC=now.isoformat(),method='Action-gradient-weighted Memory consistency',
        previous_v21='completed strict80new+80old,all40four-setting sparse video sheets actually reviewed',
        previous_v21_total_new_GPU_seconds=old['total_new_GPU_seconds'],
        previous_v21_new_aug_clean='9/10',previous_v21_new_aug_OOD='24/30',
        previous_v21_new_Memory_clean='10/10',previous_v21_new_Memory_OOD='23/30',
        previous_v21_Memory_replication_priority=False,
        plan_sha256=plan['identity_sha256'] if plan else None,jobs=jobs,observed_own_jobs=accounts,
        execution_records_scope='Submission snapshots retained unchanged; observed_own_jobs,full_jobs and actual_full5000_updates are current truth',
        CPU_qualified=qualified,smoke_completed_admitted=smoke_complete,full_jobs=full_jobs,
        full5000_state=state if full_jobs else 'not_submitted_requires_actual_smoke_review',
        actual_full5000_updates=full_updates,full5000_completed_admitted=full_complete,
        actual_data_coverage_CPU_record=actual_coverage,
        actual2500_milestone_record=str(milestone_path) if milestone2500 else None,
        actual3500_milestone_record=str(milestone3500_path) if milestone3500 else None,
        evaluation_queue=queue,evaluation_source_CPU_qualified=eval_qualified,evaluation_jobs=evaluation_jobs,
        actual_new_closed_loop_completed_trials=completed_trials,new_closed_loop_rollouts=completed_trials,
        development_results_strict_CPU_admitted=evaluation_complete,
        new_success_rate=evaluation_summary['summary'] if evaluation_complete else None,
        validation142_queue=validation_queue,validation142_source_CPU_qualified=validation_qualified,
        validation142_jobs=validation_jobs,validation142_completed_CPU_admitted=validation_complete,
        actual_CPU_learning_curve_snapshots=curve_snapshots,
        analysis_queue=analysis_queue,analysis_source_CPU_qualified=analysis_qualified,
        analysis_jobs=analysis_jobs,actual_completed_analysis_outputs=analysis_outputs,
        input_comparability_CPU_job=input_job['CPU_job'] if input_job else None,
        input_comparability_completed_and_AI_viewed=input_completed,
        input_comparability_findings=str(HERE/'monitoring/input_comparability_findings.md') if input_completed else None,
        changes=['Only detached action-gradient spatial/temporal token weighting of same auxiliary Memory relative MSE'],
        unchanged=['Same C0','native action expert and eight depth readers','teacher','v21 background/optical sequence',
                   'lambda0.1','LR1e-5','action/video FM','native inference/no online teacher','normalization/positions/RNG protocol'],
        user_GPU_hour_soft_cap=None,real_Slurm_account_partition_QOS_and_hard_capacity_enforced=True,
        final_or_reserved_used=False,goal_achieved=False,
        next='Follow SAME CPU6923082/GPU6923083/CPU6923084. Admit actual uniform16 old336/optimizer/loss/actions equality and weighted16 gradient/no-future-input/RNG/restore proofs. Only after actual smoke review decide one fixed5000 independent C0 method. No current v21 Memory extra seeds/steps; no v3final or reserved140 tuning.')
    if full_jobs:
        value['next']=(f"Smoke actually admitted and reviewed. Monitor SAME fullGPU{full_jobs['GPU_full']} and CPU{full_jobs['CPU_admit_full']}; freshC0 fixed5000, never smoke weights. Check actual first16 prefix against weighted smoke, validation0/500/1000/2000/2500/3500/5000, coverage and checkpoint restore. Full scope fixes40new+80reused exposed development, but evaluator adapter/source qualification NOT YET IMPLEMENTED; prepare it during training and submit only after actual full admission. No current v21 Memory extra steps/seeds, v3final or reserved140. Goal remains active.")
    if queue:
        value['next']=(f"Monitor same fullGPU{full_jobs['GPU_full']} and CPU{full_jobs['CPU_admit_full']}. Evaluation execution adapter is implemented and source-frozen; CPU qualification passed={eval_qualified}. Conditional CPU dispatcher{queue['CPU_dispatch']} requires successful actual full admission and source qualification before submitting exactly four10-case GPU shards. Pre-action canonical RGB/proprio/instruction/physics guard, no outcome-selected retries. All40new+80read-only controls; fixed5000 checkpoint, no v3final or reserved140, no current v21 Memory extension. Review real curves and strict paired outcomes before selecting another factor. Goal remains active.")
    if evaluation_complete:
        value['next']='Strict40new+80reused development summary exists; inspect actual plots and unfiltered gain/loss videos before choosing any replication or next factor. Frozen replication checks only prioritize follow-up, not significance or goal completion. No automatic extra steps/seeds or heldout evaluation.'
    if validation_queue:
        value['next']+=' Fixed142 validation CPU qualification passed='+str(validation_qualified)+f"; conditional dispatcher{validation_queue['CPU_dispatch']} waits for actual full admission and then submits only ONE new142 endpoint, reusing both v21 endpoint results. Keep20-window curves separate."
    if analysis_queue:
        value['next']+=' CPU-only all40 three-model sparse-frame and strict-result plotting protocol is source-frozen; qualification passed='+str(analysis_qualified)+'. Conditional analysis dispatchers wait for actual existing model evaluation/validation dispatchers, then queue readers behind their real CPU report/admission IDs. No additional GPU, policy or outcome selection.'
    previous=read(HERE/'current_state.json') if (HERE/'current_state.json').exists() else None
    (HERE/'current_state.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    paths=['STATUS.md','RUN_PLAN.yaml','README.md','METHOD_MAPPING.md']
    for spec in [read(ROOT/'alignment/v21/training_plan.json'),read(ROOT/'alignment/v21/evaluation/source_plan.json')] + ([plan] if plan else []):
        assert not set(paths)&set(spec['sources'])
    if previous and previous['state']==state and previous.get('evaluation_source_CPU_qualified')==eval_qualified and bool(previous.get('evaluation_queue'))==bool(queue) and previous.get('validation142_source_CPU_qualified')==validation_qualified and previous.get('analysis_source_CPU_qualified')==analysis_qualified and previous.get('actual_CPU_learning_curve_snapshots')==curve_snapshots and previous.get('actual_completed_analysis_outputs')==analysis_outputs and previous.get('actual_data_coverage_CPU_record')==actual_coverage and previous.get('actual2500_milestone_record')==(str(milestone_path) if milestone2500 else None) and previous.get('actual3500_milestone_record')==(str(milestone3500_path) if milestone3500 else None) and previous.get('input_comparability_completed_and_AI_viewed')==input_completed:
        print(json.dumps(value,ensure_ascii=False));return
    history=HERE/'documentation_history'/now.strftime('%Y%m%dT%H%M%S%fZ')
    for name in paths:
        p=ROOT/name
        if p.exists():
            target=history/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    lead=f"当前v22实际状态（{now.isoformat()}）：{state}。训练CPU资格通过={qualified}；smoke整体终审完成={smoke_complete}；新独立C0训练实际{full_updates}/5000，终审完成={full_complete}；评测接口CPU资格={eval_qualified}；新闭环实际{completed_trials}/40，正式汇总终审={evaluation_complete}。"
    text='\n\n'.join([lead,
        f"[当前权威状态]({HERE}/current_state.json)；[v22方法说明]({HERE}/README.md)；[v21完整实际结果]({ROOT}/alignment/v21/completed_findings.md)。",
        'v21已完成：新背景增强基线clean9/10、OOD24/30；加Memory为clean10/10、OOD23/30。旧增强基线OOD18/30。新数据有开发信号，匹配alignment无净OOD收益；两项Memory多seed优先门槛未过，不扩大该配置。',
        '本轮只改辅助对齐的token权重：clean动作loss对八份实际memory的梯度RMS，停止梯度后按每份memory归一化。教师、数据、λ0.1、LR、原native动作expert、video/action LoRA、八层reader不改。先uniform16精确旧训练回归，再独立C0weighted16。',
        ('实际前2000更新已覆盖全部308个合格训练episode和1987不同窗口，样本顺序逐项符合冻结清单；与已接纳142验证窗口的71个episode零交集。来源monitoring/coverage_actual2000.json。这里只证明后训练拆分，不声称C0预训练未见验证数据；2000更新不是2000独立示范，5000训练仍以终审为准。' if actual_coverage else '实际完整数据覆盖等待日志/终点核对，不把计划覆盖当作已测量。'),
        ('实际2500步验证和locked checkpoint文件已写出，记录monitoring/milestone2500.json；单独2500恢复未补测。原作业仍在跑完整5000，不用早期checkpoint选成绩；与均匀Memory的验证loss很接近，新闭环成功率仍未获得。' if milestone2500 else '2500里程碑尚未确认，不把文件名或计划当作已完成训练。'),
        ('实际3500步验证和locked checkpoint文件也已写出，记录monitoring/milestone3500.json。相对均匀Memory：clean动作loss +0.064%、背景−0.136%、官方光学+0.624%。自己的2500→3500 clean动作loss仍下降5.76%、背景下降15.88%；没有据此选择早期checkpoint或自动续训。仅20固定窗口离线指标，不是OOD成功率；当前仍未证明额外控制收益。' if milestone3500 else '3500验证点等待真实写出。'),
        '既有future Gaussian位置、归一化/时间/位置编码/动作协议保持。真实future只进入原视频loss，真实动作仅是训练监督；新增权重不进入推理。不是新视觉教师、从零动作头或原论文完整复现。',
        f'新评测接口已独立实现并冻结，source CPU资格={eval_qualified}；严格复用v21 canonical参考80条（包括R2更正的2条实际路径），固定40新案例和5000 checkpoint。出第一步动作前验证RGB/腕部/proprio/指令/物理起点，错误独立记录，不能按成功率重跑。条件调度仅在真实5000终审通过后提交4个10案例GPU作业，排队不是完成。',
        f'固定142窗口/71独立后训练验证episodes的补测接口CPU资格={validation_qualified}，新endpoint终审={validation_complete}；只补新模型一次，两个旧v21结果只读复用。原20窗口全部scalar必须逐项完全一致；142均值与20窗口曲线分开，离线loss不算控制收益。实际已完成CPU曲线入口：'+', '.join(curve_snapshots),
        f'全40案例×3模型录像抽帧/结果图表协议CPU资格={analysis_qualified}。固定0/128/256/384/最后已存pre-action帧，终止后留白；新素材未生成前不声称已查看。后续CPU读取严格接纳的120条记录，不新增GPU或rollout。实际完成的分析入口：'+str(analysis_outputs),
        ('补充输入核对已完成：30个OOD与同任务clean的起点状态向量/proprio/指令完全一致；全部10个sensor腕部旧视频首帧已实际AI查看，无明显视角/物体位置差异。官方噪声仅显式修改external；4个Kitchen腕部raw hash不同的根因未确认，MP4近似MAE与raw相同对照的压缩误差接近，不能据此宣称腕部扰动或预处理故障。保持方法和案例；入口monitoring/input_comparability_findings.md。无人类或完整视频审阅。' if input_completed else '补充输入核对未完整接纳，不推断相机扰动或故障。'),
        'v21严格80条已通过CPU6922414，原非canonical完整2条和中断2条另存，全部84尝试及四FAILED GPU段均保留计费。原CPU读取路由bug单独修复/复现，没有新GPU结果造假。全部40×4固定抽帧已实际AI查看，无人类/完整视频审阅。',
        'GPU小时软预算取消；现有smoke实际作业看current_state，不把排队算完成。checkpoint/asset共享盘，代码/小日志personal；不删旧结果，不改其他项目作业。v3final/140预留未使用，整体目标仍未验证。'])+'\n'
    for p in [ROOT/'STATUS.md',HERE/'STATUS.md']:p.write_text(text)
    for p in [ROOT/'RUN_PLAN.yaml',HERE/'RUN_PLAN.yaml']:p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    for name in ['README.md','METHOD_MAPPING.md']:
        p=ROOT/name;p.write_text(lead+'\n\n[当前入口]('+str(HERE/'current_state.json')+')；[已完成v21结果]('+str(ROOT/'alignment/v21/completed_findings.md')+')。以下为保留历史快照。\n\n'+p.read_text())
    (HERE/'METHOD_MAPPING.md').write_text('v22只改变同一Memory相对MSE的停止梯度token权重；原数据/teacher/λ/head/LR保持。梯度来自当前clean动作监督loss，不是attention概率或未来真实图像输入；离线加权过程推理移除。\n\n数学和实际状态见README.md/current_state.json。\n')
    print(json.dumps(value,ensure_ascii=False))


if __name__=='__main__':main()
