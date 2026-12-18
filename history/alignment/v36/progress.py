"""Report real scheduler state and logged updates for the new readout pilot."""
import json
from pathlib import Path
import subprocess

from v33.common import ROOT, now, write

BASE = ROOT / 'alignment/v36'
ROLES = ['probe', 'training_qualification', 'online_current_pilot5000', 'distilled_current_pilot5000']


def main():
    jobs = json.loads((BASE / 'jobs.json').read_text())
    ids = {str(jobs[role]) for role in ROLES if role in jobs}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw,NodeList'], text=True, timeout=60)
    scheduler = {p[0]: dict(state=p[1].split()[0], exit_code=p[2], seconds=int(p[3]), node=p[4])
                 for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    training = {}
    for source in ['online_current', 'distilled_current']:
        out = BASE / 'outputs' / f'{source}_pilot5000_attempt0/warm_theia/seed0'
        updates = out / 'updates.jsonl'
        rows = [json.loads(line) for line in updates.read_bytes().rpartition(b'\n')[0].splitlines()] if updates.exists() else []
        state_path = out / 'status.json'
        output = json.loads(state_path.read_text()) if state_path.exists() else dict(status='not run')
        actual = scheduler.get(str(jobs.get(source + '_pilot5000')), {})
        status = ('completed' if actual.get('state') == 'COMPLETED' and output['status'] == 'completed'
                  else 'failed' if actual.get('state') in ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL']
                  else 'running' if actual.get('state') == 'RUNNING' else 'planned')
        training[source] = dict(job=jobs.get(source + '_pilot5000'), status=status,
            actual_updates=rows[-1]['step'] if rows else 0, target_updates=5000,
            scheduler=actual, output_status=output['status'], output=str(out))
    qualification = []
    for label, steps in [('native_smoke16_attempt0', 16), ('zero_smoke16_attempt0', 16),
                         ('online_current_smoke16_attempt0', 16), ('distilled_current_smoke16_attempt0', 16),
                         ('online_current_smallfit128_attempt0', 128), ('distilled_current_smallfit128_attempt0', 128)]:
        path = BASE / 'outputs' / label / 'warm_theia/seed0/status.json'
        value = json.loads(path.read_text()) if path.exists() else dict(status='not run', updates_completed=0)
        log = path.with_name('updates.jsonl')
        rows = [json.loads(line) for line in log.read_bytes().rpartition(b'\n')[0].splitlines()] if log.exists() else []
        actual_updates = rows[-1]['step'] if rows else value['updates_completed']
        qualification.append(dict(label=label, status=value['status'], actual_updates=actual_updates,
                                  target_updates=steps, small_fit=value.get('small_fit')))
    q_actual = scheduler.get(str(jobs.get('training_qualification')), {})
    q_result = BASE / 'training_qualification.json'
    q_status = ('completed' if q_actual.get('state') == 'COMPLETED' and q_result.exists()
                else 'failed' if q_actual.get('state') in ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL']
                else 'running' if q_actual.get('state') == 'RUNNING' else 'planned')
    result = dict(utc=now(), status='running', probe='completed',
        qualification_status=q_status, qualification=qualification,
        actual_qualification_updates=sum(r['actual_updates'] for r in qualification),
        qualification_target_updates=320, qualification_scheduler=q_actual,
        training=training, closedloop='not run', new_rollouts=0, shared_storage_cap_bytes=400000000000)
    write(BASE / 'STATUS.json', result)
    text = ['# 当前语义读取实验进度', '', f'更新时间：{result["utc"]}。', '',
        '只读资格已完成40条检查，全部保持C0动作一致、未来memory不变，并验证新读取器收到动作梯度。', '',
        f'实际训练/恢复资格状态：{q_status}；已记录 {result["actual_qualification_updates"]}/320 次主更新。恢复探针另记，不计入主更新。', '',
        '| 资格设置 | 状态 | 主更新 |', '|---|---|---|']
    for row in qualification:
        text.append(f'| {row["label"]} | {row["status"]} | {row["actual_updates"]}/{row["target_updates"]} |')
    text += ['', '| Pilot | 状态 | 实际更新 |', '|---|---|---|']
    for source, row in training.items():
        text.append(f'| {source} | {row["status"]} | {row["actual_updates"]}/5000 |')
    text += ['', '两支均独立从C0开始。只有实际更新、拟合、恢复和原生推理检查全部通过，依赖作业才可开始pilot。新闭环评测尚未运行。', '',
             '[方法说明](README.md) · [只读实测](probe_result.json) · [固定训练计划](training_plan.json)', '']
    (BASE / 'STATUS.md').write_text('\n'.join(text))
    print(json.dumps(dict(qualification=q_status,
        qualification_updates=result['actual_qualification_updates'], training=training)), flush=True)


if __name__ == '__main__':
    main()
