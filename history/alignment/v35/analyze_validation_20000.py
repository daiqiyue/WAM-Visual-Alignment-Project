"""Compare all fixed endpoints on matched clean held-out episodes, CPU only."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from v33.common import ROOT, now, sha, write
from v34.execution import output_path
from .training_sufficiency_20000 import ARMS, episode_values

BASE = ROOT / 'alignment/v35'


def main():
    values, sources, episodes = {}, {}, {}
    reference = None
    for arm in ARMS:
        directory = (BASE / 'outputs/projected_full_to20000_attempt0/warm_theia/seed0'
                     if arm == 'projected' else output_path(arm, 20000))
        path = directory / 'validation_20000.json'
        value = json.loads(path.read_text())
        assert value['windows'] == 142 and value['episodes'] == 71
        keys = [(r['task_index'], r['sample']) for r in value['samples']]
        if reference is None:
            reference = keys
        assert keys == reference
        values[arm] = value
        episodes[arm] = episode_values(value, 'action_loss')
        assert len(episodes[arm]) == 71
        sources[str(path)] = sha(path)
    # Fix every comparison before reading paired differences; no selected subset.
    pairs = [(arm, 'baseline') for arm in ARMS if arm != 'baseline']
    pairs += [(arm, 'patch') for arm in ARMS if arm not in ['baseline', 'patch']]
    pairs += [('projected', 'cross_view')]
    comparisons, per_episode, per_task = [], [], []
    for arm, control in pairs:
        task_method, task_control = defaultdict(list), defaultdict(list)
        changes = []
        for task, episode in episodes[arm]:
            method, baseline = episodes[arm][(task, episode)], episodes[control][(task, episode)]
            delta = method - baseline
            changes.append(delta)
            task_method[task].append(method)
            task_control[task].append(baseline)
            per_episode.append(dict(arm=arm, control=control, task_index=task, episode=episode,
                method_action_loss=method, control_action_loss=baseline, difference=delta))
        task_changes = []
        for task in sorted(task_method):
            method, baseline = statistics.mean(task_method[task]), statistics.mean(task_control[task])
            task_changes.append(method - baseline)
            per_task.append(dict(arm=arm, control=control, task_index=task,
                episodes=len(task_method[task]), method_action_loss=method,
                control_action_loss=baseline, difference=method - baseline))
        assert len(task_changes) == 10
        comparisons.append(dict(arm=arm, control=control,
            mean_action_loss=values[arm]['mean_action_loss'],
            control_action_loss=values[control]['mean_action_loss'],
            relative_change_percent=100 * (values[arm]['mean_action_loss'] / values[control]['mean_action_loss'] - 1),
            episodes_improved=sum(d < 0 for d in changes), episodes_worsened=sum(d > 0 for d in changes),
            episodes_equal=sum(d == 0 for d in changes),
            tasks_improved=sum(d < 0 for d in task_changes), tasks_worsened=sum(d > 0 for d in task_changes)))
    for name, rows in [('validation_20000_pairs', comparisons),
                       ('validation_20000_episodes', per_episode), ('validation_20000_tasks', per_task)]:
        with (BASE / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = dict(status='completed', utc=now(), validation_episodes=71, validation_windows=142,
        comparisons=comparisons, source_sha256=sources, script_sha256=sha(__file__),
        additional_optimizer_updates=0, additional_rollouts=0, additional_gpu_hours=0,
        scope='post-hoc development diagnosis; fixed endpoints and evaluation protocols unchanged',
        control_benefit='requires complete paired closed-loop outcomes')
    write(BASE / 'validation_20000_snapshot.json', report)
    document = ['# 七个 20,000 步端点的逐 episode 动作验证', '',
        f'分析时间：{report["utc"]}。同一批 71 个保留 episodes、142 个固定窗口，CPU 分析，无新增训练或 rollout。', '',
        '先将每个 episode 的两个窗口取平均，再比较方向。下表负百分比表示动作 loss 更低；不将这项离线指标换算为成功率。', '',
        '| 方法 | 对照 | 动作 loss 相对变化 | 改善/退化 episodes | 改善/退化任务 |', '|---|---|---|---|---|']
    for row in comparisons:
        document.append(f'| {row["arm"]} | {row["control"]} | {row["relative_change_percent"]:+.2f}% | '
                        f'{row["episodes_improved"]}/{row["episodes_worsened"]} | '
                        f'{row["tasks_improved"]}/{row["tasks_worsened"]} |')
    document += ['', '投影候选与原跨视角使用相同教师、动作架构、辅助权重、数据和端点，主要训练差异为共享视频参数上的单向辅助梯度投影。动作 loss 的变化描述局部保护是否转化为离线拟合改善；不能直接说明 OOD 稳健性提高。', '',
        '比较使用已完成训练后的开发诊断，尚未测量训练 seed 间方差，不作普遍显著性或单一因果解释。固定端点和 LIBERO-Plus 案例保持不变。', '',
        '[逐 episode](validation_20000_episodes.csv) · [逐任务](validation_20000_tasks.csv) · [来源哈希](validation_20000_snapshot.json)', '']
    (BASE / 'validation_20000.md').write_text('\n'.join(document))
    print(json.dumps(dict(status='completed', comparisons=comparisons)), flush=True)


if __name__ == '__main__':
    main()
