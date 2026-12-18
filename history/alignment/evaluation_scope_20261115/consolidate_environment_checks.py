"""Reuse valid environment checks; do not pool these as policy trials."""
from pathlib import Path
import csv
import json
import os
import subprocess
from v33.common import now, sha, write

BASE = Path(__file__).resolve().parent


def main():
    canonical = json.loads((BASE / 'environment_smoke_plan.json').read_text())
    attempts = []
    for folder in [BASE, BASE / 'attempt2', BASE / 'attempt3', BASE / 'attempt4']:
        path = folder / 'environment_smoke_status.json'
        if path.exists():
            value = json.loads(path.read_text())
            assert value['status'] != 'running'
            attempts.append((path, value))
    assert len(attempts) == 4
    merged = []
    for case in canonical['cases']:
        candidates = [(path, result) for path, attempt in attempts for result in attempt['results']
            if result['official_id'] == case['official_id']]
        valid = [(p, r) for p, r in candidates if r['result']['status'] == 'environment_passed_not_policy_success'
            and r['receipt']['returncode'] == 0 and not r['receipt']['timeout']]
        path, selected = valid[-1] if valid else candidates[-1]
        result = selected['result']
        assert result['case']['name'] == case['name']
        assert result['case']['bddl_sha256'] == case['bddl_sha256']
        assert result['case']['init_sha256'] == case['init_sha256']
        assert not result['policy_loaded'] and not result['teacher_loaded'] and result['new_policy_rollouts'] == 0
        if valid:
            assert result['provided_state_dimension'] == result['simulator_state_dimension']
            assert result['proprio_dimension'] == 8 and result['policy_success'] is None
        merged.append(dict(category=case['category'], official_id=case['official_id'], name=case['name'],
            status=result['status'], source=str(path), source_sha256=sha(path), GPU_job=result['job'],
            init_state_row=0, environment_seed=7, provided_state_dimension=result.get('provided_state_dimension'),
            simulator_state_dimension=result.get('simulator_state_dimension'), actual_robot_models=result.get('actual_robot_models'),
            actual_language=result.get('actual_language'), image_assets=result.get('image_assets'),
            error=result.get('error'), policy_success=None))
    jobs = {str(attempt['GPU_job']) for _, attempt in attempts}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(jobs)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
        for line in raw.splitlines() if (p := line.split('|'))[0] in jobs}
    assert set(states) == jobs
    passed = sum(row['status'] == 'environment_passed_not_policy_success' for row in merged)
    report = dict(status='completed_environment_checks_only' if passed == 7 else 'completed_with_remaining_environment_errors',
        utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], passed=passed, attempted_unique_cases=7, rows=merged,
        source_plan_sha256=canonical['identity_sha256'], scheduler=states,
        allocated_GPU_seconds_including_failed_attempts=sum(v['seconds'] for v in states.values()),
        new_policy_rollouts=0, training_use_of_Plus_assets=False, benchmark_success_rate=None,
        full_Long_ready=False, exposure='Seven fixed representative development infrastructure cases, not unseen final.',
        interpretation='Reuse only successful infrastructure checks across unchanged official cases. These are not policy trials or seven-category/full-Long benchmark results.')
    write(BASE / 'environment_compatibility_summary.json', report)
    with (BASE / 'environment_compatibility.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(merged[0])); writer.writeheader(); writer.writerows(merged)
    text = ['# 七类代表性环境：实际兼容检查汇总', '',
        f'{passed}/7个环境通过，未加载策略或教师，0条新增策略rollout。首次失败及后续所有重试均保留；通过的案例复用，不为增加通过数重复运行。', '',
        '| 类别 | 官方ID | 状态 | 来源GPU作业 |', '|---|---:|---|---:|']
    text += [f"|{r['category']}|{r['official_id']}|{r['status']}|{r['GPU_job']}|" for r in merged]
    text += ['', '同一固定案例使用官方初始状态第0行、seed7、10次noop；检查模型/状态维度、两相机RGB、8维proprio、官方语言及机器人配置。布局初始状态用变体文件reshape1×N，未偷换为基础任务第7/8行。', '',
        '这是每类一个代表的环境检查，不证明2519个Long变体全部就绪，不是控制成功率或完整LIBERO-Plus。新尝试全部视为开发曝光。训练数据仍只有clean LIBERO-10。', '',
        f"全部四次环境作业（含错误）分配GPU {report['allocated_GPU_seconds_including_failed_attempts']}秒；模型训练/只读表示诊断费用分开。", '',
        '[逐例CSV](environment_compatibility.csv) · [全部来源与会计](environment_compatibility_summary.json)', '']
    (BASE / 'environment_compatibility_findings.md').write_text('\n'.join(text))
    plan_path = BASE / 'RUN_PLAN.yaml'
    plan = json.loads(plan_path.read_text())
    plan.update(status=report['status'], updated_utc=now(), representative_environment_checks_passed=passed,
        representative_environment_summary='environment_compatibility_summary.json',
        full_Long_policy_evaluation='notrun', full_Long_environment_readiness=False, new_rollouts=0)
    write(plan_path, plan)
    (BASE / 'STATUS.md').write_text('\n'.join(text))


if __name__ == '__main__':
    main()
