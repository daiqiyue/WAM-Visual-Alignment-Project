"""Report actual segment status without counting queued work as completed."""
import json
import subprocess
from .common import BASE, now, write
from .execution import output_path, read_status, segment_rows

ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage', 'weighted']


def main():
    jobs = json.loads((BASE / 'jobs.json').read_text())
    ids = [str(value) for value in jobs.values() if isinstance(value, int)]
    raw = subprocess.check_output(['squeue', '-h', '-j', ','.join(ids), '-o', '%i|%T|%M|%R'], text=True)
    live = {}
    for line in raw.splitlines():
        job, state, elapsed, location = line.split('|', 3)
        live[job] = dict(state=state, elapsed=elapsed, location_or_reason=location)
    accounting = subprocess.check_output(['sacct', '-j', ','.join(ids), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode'], text=True)
    recorded = {}
    for line in accounting.splitlines():
        job, state, exit_code = line.split('|')[:3]
        if job.isdigit():
            recorded[job] = dict(state=state, exit_code=exit_code)
    probe_path = BASE / 'probe/result.json'
    probe = json.loads(probe_path.read_text()) if probe_path.exists() else dict(status=live.get(str(jobs['probe']), {}).get('state', 'unverified'))
    methods = {}
    for arm in ARMS:
        mode = 'warm_baseline' if arm == 'baseline' else 'warm_theia'
        stages = []
        latest = 0 if arm == 'weighted' else 2000
        for stop in [5000, 10000, 15000, 20000]:
            status_path = output_path(arm, stop) / 'status.json'
            job = jobs.get(f'{arm}_to{stop}')
            state = read_status(status_path)
            scheduler = live.get(str(job), recorded.get(str(job)))
            if scheduler and scheduler['state'].split()[0] in ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL']:
                state = dict(state, status='failed')
            elif state['status'] in ['not run', 'unreadable'] and scheduler:
                state = dict(state, status=scheduler['state'].lower())
            rows = segment_rows(arm, stop)
            if rows:
                latest = max(latest, rows[-1]['step'])
            stages.append(dict(stop=stop, job=job, status=state.get('status'),
                               updates_completed=state.get('updates_completed'), scheduler=scheduler,
                               output=str(status_path.parent)))
        smoke = BASE / 'outputs' / f'{arm}_smoke_attempt0' / mode / 'seed0/status.json'
        smoke_status = read_status(smoke)
        methods[arm] = dict(latest_total_updates=latest, target_updates=20000, segments=stages,
                            smoke_status=smoke_status, completed=stages[-1]['status'] == 'completed')
    evaluation = {}
    for arm in ARMS:
        shards = []
        for shard in range(7):
            value = read_status(BASE / 'evaluation' / arm / f'shard{shard}/status.json')
            job = jobs.get(f'eval_{arm}_{shard}')
            scheduler = live.get(str(job), recorded.get(str(job)))
            status = value['status']
            if scheduler and scheduler['state'].split()[0] in ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL']:
                status = 'failed'
            elif status in ['not run', 'unreadable'] and scheduler:
                status = scheduler['state'].lower()
            shards.append(dict(shard=shard, job=job, status=status,
                               valid_trials=value.get('completed_trials', 0), scheduler=scheduler))
        evaluation[arm] = dict(valid_trials=sum(row['valid_trials'] for row in shards), shards=shards,
                               completed=all(row['status'] == 'completed' for row in shards))
    evaluation_status = 'not run'
    if any(key.startswith('eval_') for key in jobs):
        evaluation_status = 'running'
    if all(value['completed'] for value in evaluation.values()):
        evaluation_status = 'completed'
    result = dict(updated_utc=now(), status='running', probe=probe.get('status'), methods=methods,
                  preserved_failed_attempts=jobs.get('failed_attempts', []),
                  live_jobs=live, new_evaluation=evaluation_status, evaluation=evaluation,
                  shared_storage_cap_bytes=400_000_000_000)
    write(BASE / 'STATUS.json', result)
    lines = ['# 当前进度', '', f'更新时间为 {result["updated_utc"]}。', '',
        '目标端点为各分支 20,000 步。既有五个分支接续各自独立 C0 的 2,000 步权重，新加权分支从 C0 开始。', '',
        '| 分支 | 已完成的总更新步数 | 首段状态 | 20,000 步完成 |', '|---|---|---|---|']
    for arm, value in methods.items():
        lines.append(f'| {arm} | {value["latest_total_updates"]} | {value["segments"][0]["status"]} | {value["completed"]} |')
    total_trials = sum(value['valid_trials'] for value in evaluation.values())
    lines.extend(['', f'动作敏感度只读诊断为 {result["probe"]}。新闭环评测状态为 {evaluation_status}，有效 rollout 为 {total_trials}/840。', '',
        '同一节点的四个作业曾以 SIGBUS 退出，失败日志及原目录完整保留。恢复使用通过 CPU 完整性检查的 checkpoint，并逐步核对重算后缀的样本、损失和梯度范数。恢复路径见 execution_manifest.json。', '',
        'Slurm 每用户最多提交 50 个作业，采用前段完成后提交后段的方式推进。已有待运行远期作业的取消记录保存在 jobs.json。', '',
        '数据来自 clean LIBERO-10。训练结束后直接执行固定 LIBERO-Plus 视觉扰动开发清单，目标为 6 个分支各 140 条，条件分支的实际执行状态单独记录。GPU 时间服从 PACE 资源限制，课程共享目录整体上限为 400 GB。'])
    (BASE / 'STATUS.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(probe=result['probe'], methods={k: dict(updates=v['latest_total_updates'], segment=v['segments'][0]['status']) for k,v in methods.items()})))


if __name__ == '__main__':
    main()
