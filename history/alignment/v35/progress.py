"""Read actual scheduler and output state for the independent candidate."""
import json
from pathlib import Path
import subprocess
from v33.common import ROOT, now, write

BASE = ROOT / 'alignment/v35'


def main():
    jobs = json.loads((BASE / 'jobs.json').read_text())
    ids = [str(value) for key, value in jobs.items() if key == 'training_qualification'
           or key.startswith('projected_to') or key.startswith('eval_projected_')]
    raw = subprocess.check_output(['squeue', '-h', '-j', ','.join(ids),
                                   '-o', '%i|%T|%M|%R'], text=True)
    live = {}
    for line in raw.splitlines():
        job, state, elapsed, node = line.split('|', 3)
        live[job] = dict(state=state, elapsed=elapsed, node_or_reason=node)
    stages, latest = [], 0
    for stop in [5000, 10000, 15000, 20000]:
        out = BASE / 'outputs' / f'projected_full_to{stop:05d}_attempt0/warm_theia/seed0'
        status_path = out / 'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else dict(status='not run')
        log = out / 'updates.jsonl'
        if log.exists():
            rows = [json.loads(line) for line in log.read_bytes().rpartition(b'\n')[0].splitlines()]
            if rows:
                latest = max(latest, rows[-1]['step'])
        job = jobs.get(f'projected_to{stop}')
        stages.append(dict(stop=stop, job=job, scheduler=live.get(str(job)),
                           output_status=status, output=str(out)))
    shards = []
    for shard in range(7):
        path = BASE / f'evaluation/projected/shard{shard}/status.json'
        value = json.loads(path.read_text()) if path.exists() else dict(status='not run', completed_trials=0)
        job = jobs.get(f'eval_projected_{shard}')
        shards.append(dict(shard=shard, job=job, scheduler=live.get(str(job)),
                           status=value['status'], valid_trials=value['completed_trials']))
    trials = sum(item['valid_trials'] for item in shards)
    evaluation_status = 'running' if any(key.startswith('eval_projected_') for key in jobs) else 'not run'
    if all(item['status'] == 'completed' and item['valid_trials'] == 20 for item in shards):
        evaluation_status = 'completed'
    result = dict(utc=now(), status='completed' if (BASE / 'completion.json').exists() else 'running',
        scope='independent projected alignment candidate',
        read_only_qualification='completed', training_qualification='completed',
        actual_main_training_updates=latest, target_updates=20000, stages=stages,
        new_closedloop_trials=trials, evaluation_status=evaluation_status, evaluation_shards=shards,
        shared_storage_cap_bytes=400000000000)
    write(BASE / 'STATUS.json', result)
    lines = ['# 候选训练进度', '', f'更新时间为 {result["utc"]}。', '',
        '40 条只读测量与三个 16 步训练资格运行已完成。零修正的原生等价性、有效投影更新和保存恢复检查通过。', '',
        f'完整候选训练独立从 C0 开始，实际记录 {latest}/20,000 次主更新。', '',
        '| 训练段端点 | 作业 | 输出状态 | Slurm 当前状态 |', '|---|---|---|---|']
    for stage in stages:
        scheduler = stage['scheduler']
        lines.append(f'| {stage["stop"]} | {stage["job"]} | {stage["output_status"]["status"]} | '
                     f'{scheduler["state"] if scheduler else "无活动分配"} |')
    lines += ['', f'预定开发评测当前为 {evaluation_status}，有效记录 {trials}/140。成功率由完整逐案例核验后汇总。', '',
        '[固定协议](training_plan.json) · [训练资格实测](training_qualification.md) · [数值检查](findings.md)', '']
    (BASE / 'STATUS.md').write_text('\n'.join(lines))
    print(json.dumps(dict(utc=result['utc'], actual_updates=latest, live_jobs=live)), flush=True)


if __name__ == '__main__':
    main()
