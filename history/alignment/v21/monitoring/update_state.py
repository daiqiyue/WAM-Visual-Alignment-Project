"""Refresh mutable entry points from actual artifacts/sacct; never launch or cancel."""
import datetime
import json
from pathlib import Path
import shutil
import subprocess
from v21.common import HERE as BASE, ROOT, MODES, read


def main():
    now = datetime.datetime.now(datetime.timezone.utc)
    training = read(BASE / 'training_plan.json')
    evaluation = read(BASE / 'evaluation/source_plan.json')
    offline = read(BASE / 'validation71/offline_plan.json')
    records = {}
    record_paths = [BASE / 'training_jobs.json', BASE / 'evaluation/conditional_jobs.json',
        BASE / 'evaluation/post_analysis_revision1/conditional_jobs_revision1.json',
        BASE / 'evaluation/recovery1/conditional_jobs.json',
        BASE / 'evaluation/recovery1/jobs.json',
        BASE / 'evaluation/recovery2/conditional_jobs.json',
        BASE / 'evaluation/recovery2/jobs.json',
        BASE / 'evaluation/recovery2/post_analysis_revision1/jobs.json',
        BASE / 'evaluation/jobs.json', BASE / 'validation71/conditional_jobs.json']
    record_paths += list((BASE / 'validation71').glob('*_jobs.json'))
    record_paths += list((BASE / 'monitoring').glob('curves*_job.json'))
    ids, gpu_ids = set(), set()

    def collect(value):
        if not isinstance(value, dict):
            return
        for key, item in value.items():
            if isinstance(item, str) and item.isdigit() and key.upper().startswith(('GPU', 'CPU')):
                ids.add(item)
                if key.upper().startswith('GPU'):
                    gpu_ids.add(item)
            if isinstance(item, dict):
                collect(item)

    for path in record_paths:
        if path.exists():
            value = read(path)
            records[str(path.relative_to(BASE))] = value
            collect(value)
    raw = subprocess.check_output(['sacct', '-n', '-P', '-j', ','.join(sorted(ids)),
        '--format=JobID,State,ElapsedRaw,ExitCode,Partition'], text=True)
    accounts = {}
    for line in raw.splitlines():
        fields = line.split('|')
        if fields[0] in ids:
            accounts[fields[0]] = dict(state=fields[1], elapsed_seconds=int(fields[2]),
                                        exit_code=fields[3], partition=fields[4])
    progress, admitted = {}, {}
    for mode in MODES:
        out = BASE / 'outputs' / training['labels']['full'] / mode / 'seed0'
        status = read(out / 'status.json')
        text = (out / 'updates.jsonl').read_text()
        lines = text.splitlines() if text.endswith('\n') else text.splitlines()[:-1]
        curve = [json.loads(line) for line in (out / 'validation_curve.jsonl').read_text().splitlines()]
        progress[mode] = dict(GPU_job=status['job_id'], state=status['status'],
            completed_updates_observed=len(lines), status_snapshot_updates=status['updates_completed'],
            planned_updates=5000, actual_validation_steps=[r['step'] for r in curve])
        path = BASE / f'full_{mode}_admission.json'
        proof = read(path) if path.exists() else None
        admitted[mode] = bool(proof and proof['passed'] and proof['plan_sha256'] == training['identity_sha256']
                              and accounts.get(proof['CPU_job'], {}).get('state') == 'COMPLETED')
    reportpath = BASE / 'evaluation/summary.json'
    report = read(reportpath) if reportpath.exists() else None
    control_admitted = bool(report and accounts.get(report['CPU_job'], {}).get('state') == 'COMPLETED')
    completed_costs = {j: accounts[j]['elapsed_seconds'] for j in gpu_ids if j in accounts
        and accounts[j]['state'].split()[0] in ['COMPLETED', 'FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'CANCELLED']}
    live_costs = {j: accounts[j]['elapsed_seconds'] for j in gpu_ids if j in accounts
                  and accounts[j]['state'] in ['RUNNING', 'COMPLETING']}
    latest_curve = None
    for path in (BASE / 'monitoring').glob('actual*_CPU_*/summary.json'):
        value = read(path)
        if accounts.get(value['CPU_job'], {}).get('state') == 'COMPLETED':
            if latest_curve is None or value['step'] > latest_curve['step']:
                latest_curve = dict(step=value['step'], CPU_job=value['CPU_job'],
                    summary=str(path), report=str(path.parent / 'report.md'), figures=value['figures'],
                    AI_review=(path.parent / 'AI_image_review.json').exists())
    paths = ['README.md', 'STATUS.md', 'RUN_PLAN.yaml', 'METHOD_MAPPING.md',
             'alignment/v21/README.md', 'alignment/v21/STATUS.md', 'alignment/v21/RUN_PLAN.yaml',
             'alignment/v21/METHOD_MAPPING.md', 'alignment/v21/continuation.json']
    for contract in [training, evaluation, offline]:
        assert not set(paths) & set(contract['sources']), 'Never rewrite a frozen source'
    history = BASE / 'documentation_history' / ('actual_progress_' + now.strftime('%Y%m%dT%H%M%S%fZ'))
    for name in paths:
        path = ROOT / name
        if path.exists():
            dest = history / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    control_jobs = records.get('evaluation/jobs.json', {}).get('jobs', {})
    control_gpu_ids = [row['GPU'] for mode in MODES
                       for row in control_jobs.get(mode, {}).values()]
    control_started = bool(control_gpu_ids)
    recovery_jobs = records.get('evaluation/recovery1/jobs.json', {}).get('jobs', {})
    recovery_gpu_ids = [row['GPU'] for mode in MODES
                        for row in recovery_jobs.get(mode, {}).values()]
    failed_control_ids = [j for j in control_gpu_ids if accounts.get(j, {}).get('state') == 'FAILED']
    recovery_active = bool(failed_control_ids) and not control_admitted
    canonical_correction_active = (BASE / 'evaluation/recovery2/conditional_jobs.json').exists() and not control_admitted
    state = ('v21_control_completed_development_requires_review' if control_admitted else
             'v21_native80_executed_canonical_start_correction_in_progress' if canonical_correction_active else
             'v21_full5000_admitted_native80_infrastructure_resume_pending_or_running'
             if recovery_active else
             'v21_full5000_admitted_native80_running_or_queued_extended142_in_progress'
             if all(admitted.values()) and control_started else
             'v21_full5000_completed_admitted_control_pending' if all(admitted.values()) else
             'v21_two_independent_C0_full5000_running_fixed_evaluation_and142_CPU_qualified')
    continuation = read(BASE / 'continuation.json')
    continuation.update(state=state, checked_UTC=now.isoformat(),
        actual_new_full_updates_by_arm=progress,
        actual_new_full_updates=sum(v['completed_updates_observed'] for v in progress.values()),
        full_training_admitted_by_arm=admitted, full_training_completed=all(admitted.values()),
        actual_new_admitted_rollouts=report['new_valid_trials'] if control_admitted else 0,
        new_success_rate=report['summary'] if control_admitted else None,
        observed_own_jobs=accounts, execution_records=records,
        evaluation_source_plan_sha256=evaluation['identity_sha256'], evaluation_sources=len(evaluation['sources']),
        offline142_plan_sha256=offline['identity_sha256'], offline142_sources=len(offline['sources']),
        analysis_only_JSON_revision='alignment/v21/evaluation/post_analysis_revision1/plan.json',
        latest_actual_curves=latest_curve,
        original_control_failed_GPU_ids=failed_control_ids,
        infrastructure_recovery_GPU_ids=recovery_gpu_ids,
        infrastructure_recovery_plan='alignment/v21/evaluation/recovery1/plan.json' if recovery_active or recovery_gpu_ids else None,
        canonical_input_correction_records=records.get('evaluation/recovery2/jobs.json'),
        new_completed_GPU_seconds=sum(completed_costs.values()), completed_GPU_accounting=completed_costs,
        running_GPU_elapsed_snapshot_seconds=live_costs,
        cost_scope='Only v21 jobs from owned submission records; smoke once, old references/data not recharged; running elapsed provisional',
        user_GPU_hour_soft_cap=None, goal_achieved=False,
        next='Monitor SAME full6916208/6916210 without recipe change/restart. After actual CPU6916209/6916211, '
             'CPU6917398 submits locked80 new control trials; CPU6917293 submits two new142 endpoints. '
             'Old Aug142 GPU6917349/CPU6917350 runs separately; old Memory142 and80 controls reused. '
             'Read actual terminal proofs and all outcomes before any next-method/seed decision. '
             'No extra steps/teacher/head/LR/weight changes, v3final rerun or reserved140 use.')
    if all(admitted.values()):
        continuation['next'] = (
            'Both independent5000 models are COMPLETED and actually CPU-admitted; never rerun training or smoke. '
            'Monitor SAME native80 GPU jobs recorded in evaluation/jobs.json and their CPU_report; '
            'monitor SAME new_aug/new_memory142 GPU/CPU pairs and comparison6920483. '
            'Keep partial rollout records separate from admitted full results. After terminal report, inspect all '
            'paired gains/losses, figures,142 endpoints and costs before ONE next-method/seed decision. '
            'No automatic extension or replication, no v3final rerun or reserved140 use; goal not achieved.')
    if control_admitted:
        continuation['next'] = (
            'Native80 new plus80 reused control report is actually CPU-admitted. Review every paired outcome, '
            'actual result figures, same-start/input and336-parameter restoration proofs; combine completed '
            '142 endpoint diagnostics and real GPU accounting. Apply predeclared replication PRIORITY, '
            'then record ONE evidence-based decision; do not equate loss or one-seed development with '
            'credible general OOD gains. No v3final or reserved140 tuning; full goal remains unproven.')
    elif canonical_correction_active:
        continuation['next'] = (
            'Both5000 trainings and four142 endpoints completed/admitted. All80 native cases executed, '
            'but two original completed clean starts differ in RGB hashes from locked v16 references '
            '(physics/proprio equal). Two R1 GPU jobs completed native10 each then FAILED correct strict '
            'postcheck against original partial RGB; recovered partial inputs match canonical v16. '
            'Follow recovery2 CPU all80 audit and ONE two-case GPU job selecting ALL canonical-input '
            'mismatches independent of outcome; preserve original80 records and two aborted traces. '
            'No tolerance relaxation or policy-failure retry. Only after canonical80 CPU admission '
            'aggregate scores/apply original priority and inspect all40 four-model video sheets. '
            'Count every failed allocation once. No new training, seed, v3final or reserved140; goal active.')
    elif recovery_active:
        continuation['next'] = (
            'Both5000 trainings and all four142 endpoints are completed/admitted; never rerun training. '
            'Two native shards terminated FAILED with renderer EOF then cleanup BrokenPipe; original root cause unknown. '
            'Preserve62 completed outcomes including true step-limit failures. Follow frozen recovery1 '
            'qualification and SAME two resume jobs for remaining18 cases; no checkpoint/case/RNG change. '
            'Include both original failed GPU segments and resumed segments once. Do not aggregate new control '
            'success until all80 plus CPU audit complete; then review paired gains/losses and142 diagnostics. '
            'No automatic new seed/step/method; v3final and reserved140 not run. Goal remains unproven.')
    continuation['jobs'].update(state=state, checked_UTC=now.isoformat(),
        new_completed_updates=continuation['actual_new_full_updates'],
        new_policy_rollouts=continuation['actual_new_admitted_rollouts'])
    continuation['execution_records_scope'] = 'Historical submission snapshots; current truth is observed_own_jobs, progress and actual terminal admissions, not submission-time counters.'
    endpoint_states = {'old_memory': 'completed_read_only_reuse_previous_v20_142'}
    for setting in ['old_aug', 'new_aug', 'new_memory']:
        proofpath = BASE / 'validation71' / f'{setting}_admission.json'
        if proofpath.exists():
            proof = read(proofpath)
            endpoint_states[setting] = ('completed_admitted' if proof['passed'] and
                accounts.get(proof['CPU_job'], {}).get('state') == 'COMPLETED' else 'GPU_complete_CPU_admission_pending')
        else:
            jobs = records.get(f'validation71/{setting}_jobs.json')
            endpoint_states[setting] = (accounts.get(jobs['GPU_job'], {}).get('state', 'submitted_not_verified')
                                        if jobs else 'not_run_waiting_actual_training_admission')
    continuation['offline142_endpoint_states'] = endpoint_states
    (BASE / 'continuation.json').write_text(json.dumps(continuation, ensure_ascii=False, indent=2) + '\n')
    plan = read(BASE / 'RUN_PLAN.yaml')
    plan.update(updated_UTC=now.isoformat(), state=state,
        jobs=continuation['jobs'],
        canonical_continuation=str(BASE / 'continuation.json'), observed_own_jobs=accounts,
        actual_new_full_updates=continuation['actual_new_full_updates'], actual_new_full_updates_by_arm=progress,
        full_training_completed=all(admitted.values()), actual_new_admitted_rollouts=continuation['actual_new_admitted_rollouts'],
        new_success_rate=continuation['new_success_rate'], latest_actual_curves=latest_curve,
        evaluation_source_plan_sha256=evaluation['identity_sha256'], evaluation_sources=len(evaluation['sources']),
        offline142_plan_sha256=offline['identity_sha256'], offline142_sources=len(offline['sources']),
        offline142_endpoint_states=endpoint_states,
        execution_records=records, new_completed_GPU_seconds=continuation['new_completed_GPU_seconds'],
        running_GPU_elapsed_snapshot_seconds=live_costs, user_GPU_hour_soft_cap=None,
        next=continuation['next'], goal_achieved=False)
    for path in [BASE / 'RUN_PLAN.yaml', ROOT / 'RUN_PLAN.yaml']:
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    label = '、'.join(f"{mode}：{progress[mode]['completed_updates_observed']}/5,000" for mode in MODES)
    lead = f"v21最新实际进度（{now.isoformat()}）：{label}。完整训练完成终审{sum(admitted.values())}/2；新增已终审闭环{continuation['actual_new_admitted_rollouts']}条，未完成成绩保持空。"
    links = f"[权威状态]({BASE}/continuation.json)；[真实smoke]({BASE}/smoke_completed_findings.md)；[固定闭环协议]({BASE}/evaluation/README.md)；[142端点协议]({BASE}/validation71/README.md)。"
    lines = [lead, '', links, '', '两组均独立同C0，保留native动作expert、video/action LoRA和八层residual readers。'
        '只比较训练图像覆盖（原光度半支路→同状态桌面纹理），无对齐/Memory0.1匹配；teacher、head、LR和loss权重不变。', '',
        'smoke GPU6916206/776秒与CPU6916207/50秒实际完成。原Aug16的336参数/optimizer/144字段/动作精确等值；'
        '新两组恢复、noise/位置/梯度通过。首BG H17加权辅助/动作梯度比约0.0409%，单样本不作控制因果推断。', '',
        '闭环565源冻结、CPU6917188/20秒通过；80新＋80旧、固定5000、每模型40个旧开发案例。'
        '汇总JSON类型修正单独revision1，72组等价检查通过；仅本项目pending CPU6917189被6917398替代，原policy来源保持。', '',
        '142验证743源冻结、CPU6917288/51秒通过；旧Memory142直接复用，旧Aug与两个新端点补测。'
        '原20逐标量精确复现才接纳，142端点与20曲线分开。', '']
    if latest_curve:
        lines += [f"最新实际{latest_curve['step']}步曲线CPU{latest_curve['CPU_job']}已完成：[报告]({latest_curve['report']})。"
                  '下降不等于闭环收益；部分指标和任务可能退化，保留全部原始点。', '']
    if canonical_correction_active:
        lines += ['80条原生案例均已执行，但原两个失败分片各有1条已完成clean案例首RGB哈希不匹配锁定v16对照；'
                  '物理状态和proprio一致，渲染差异根因未确定。两份R1续跑执行完毕后在严格RGB后检FAILED，'
                  '未放行成绩。原记录完整保留，只按所有首输入不匹配规则固定两条做一次canonical输入修正；'
                  '不根据成功率选案例，不放宽配对要求、不重跑其余真实失败。'
                  '看[evaluation/recovery2](' + str(BASE / 'evaluation/recovery2') + ')实际CPU资格、作业与终审。', '']
    elif recovery_active:
        lines += ['闭环6个分片已完成，2个分片因renderer EOF/BrokenPipe真正终止FAILED；根因尚未确定。'
                  '已有62条有效结果保留（含真实步数上限失败），只恢复18条未完成案例。'
                  '新恢复作业以[evaluation/recovery1/jobs.json](' + str(BASE / 'evaluation/recovery1/jobs.json') +
                  ')及CPU终审为准；不把中断尝试记为策略失败，也不重跑已完成失败。', '']
    lines += [f"本轮已终态GPU累计{continuation['new_completed_GPU_seconds']}秒，运行费用另为快照；旧v16/v20不重计。"
              '用户GPU小时软上限取消，实际Slurm账户/QOS/分区、硬容量与权限保留；不修改其他项目作业。', '',
              'v20固定C0负结果18/30对21/30及全部40配对截图审阅保留，不扩其seed/步数。'
              '发布C0见过libero_all，本项目后训练仅LIBERO-10；v3final不重跑，140预留不运行。整体目标未达，保持active。']
    text = '\n'.join(lines) + '\n'
    (BASE / 'STATUS.md').write_text(text)
    (ROOT / 'STATUS.md').write_text(text + '\n先前状态完整归档：' + str(history / 'STATUS.md') + '\n')
    for path in [BASE / 'README.md', ROOT / 'README.md']:
        old = path.read_text()
        prefix = lead + '\n\n' + links + '\n\n以下为保留历史快照；旧running/pending以当前continuation为准。\n\n'
        path.write_text(prefix + old)
    for path in [BASE / 'METHOD_MAPPING.md', ROOT / 'METHOD_MAPPING.md']:
        path.write_text(lead + '\n\n当前比较与来源见[方法说明](' + str(BASE / 'METHOD_MAPPING.md') + ')；旧阶段条目保留为历史。\n\n' + path.read_text())
    print(json.dumps(dict(state=state, checked_UTC=now.isoformat(), progress=progress,
        full_admitted=admitted, new_admitted_rollouts=continuation['actual_new_admitted_rollouts'],
        new_completed_GPU_seconds=continuation['new_completed_GPU_seconds'],
        latest_curve=latest_curve, history=str(history)), ensure_ascii=False))


if __name__ == '__main__':
    main()
