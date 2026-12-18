"""Paired episode-level analysis of existing 5k and 10k validation records."""
import csv
import json
from collections import defaultdict
from statistics import mean

from .common import BASE, load_plan, now, sha, write
from .execution import output_path
from .submit_ready import ARMS


def main():
    destination = BASE / 'validation_10000_snapshot.json'
    assert not destination.exists(), destination
    plan = load_plan('training_plan.json')
    measurements = {}
    sources = {}
    for arm in ARMS:
        for step in [5000, 10000]:
            path = output_path(arm, step) / f'validation_{step:05d}.json'
            value = json.loads(path.read_text())
            assert value['windows'] == 142 and value['episodes'] == 71
            measurements[arm, step] = value
            sources[str(path)] = sha(path)
    reference = measurements['baseline', 10000]['samples']
    keys = [(row['sample'], row['task_index']) for row in reference]
    assert len(set(keys)) == 142
    for value in measurements.values():
        assert [(row['sample'], row['task_index']) for row in value['samples']] == keys
    episode_rows = []
    summaries = {}
    for arm in ARMS:
        groups = defaultdict(list)
        for index, (sample, task) in enumerate(keys):
            current = measurements[arm, 10000]['samples'][index]
            previous = measurements[arm, 5000]['samples'][index]
            groups[sample.split(':')[0], task].append(dict(
                action=current['action_loss'], previous=previous['action_loss'],
                baseline=reference[index]['action_loss'],
                patch=measurements['patch', 10000]['samples'][index]['action_loss']))
        assert len(groups) == 71 and all(len(rows) == 2 for rows in groups.values())
        rows = []
        for (episode, task), values in sorted(groups.items()):
            row = dict(arm=arm, episode=episode, task_index=task, windows=2,
                **{field: mean(value[field] for value in values)
                   for field in ['action', 'previous', 'baseline', 'patch']})
            row.update(delta_from_5000=row['action'] - row['previous'],
                       delta_vs_baseline=row['action'] - row['baseline'],
                       delta_vs_patch=row['action'] - row['patch'])
            rows.append(row)
        episode_rows.extend(rows)
        tasks = {task: mean(row['delta_vs_baseline'] for row in rows if row['task_index'] == task)
                 for task in range(10)}
        assert len(tasks) == 10
        current, previous = measurements[arm, 10000], measurements[arm, 5000]
        summaries[arm] = dict(
            validation={key: value for key, value in current.items() if key != 'samples'},
            changes_from_5000_percent={key: 100 * (current[key] / previous[key] - 1)
                for key in current if key.startswith('mean_')},
            action_loss_vs_baseline_percent=100 * (current['mean_action_loss'] /
                measurements['baseline', 10000]['mean_action_loss'] - 1),
            higher_loss_episodes_vs_baseline=sum(row['delta_vs_baseline'] > 0 for row in rows),
            higher_loss_episodes_vs_patch=sum(row['delta_vs_patch'] > 0 for row in rows),
            improved_episodes_from_5000=sum(row['delta_from_5000'] < 0 for row in rows),
            higher_loss_tasks_vs_baseline=sum(value > 0 for value in tasks.values()),
            task_mean_loss_difference_vs_baseline=tasks)
    result = dict(utc=now(), status='completed', plan_sha256=plan['identity_sha256'],
        scope='existing clean validation, 71 episodes with two windows each',
        analysis='post hoc descriptive comparison; no checkpoint selection or hyperparameter change',
        script_sha256=sha(__file__), sources=sources, arms=summaries,
        new_gpu_updates=0, new_rollouts=0)
    write(destination, result)
    with (BASE / 'validation_10000_episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episode_rows[0]))
        writer.writeheader()
        writer.writerows(episode_rows)
    lines = ['# 10,000 步验证的逐 episode 比较', '',
        f'记录时间为 {result["utc"]}。', '',
        '使用已有的 71 个独立保留 episodes、142 个固定窗口。每个 episode 的两个窗口先取平均。全部设置的窗口和任务顺序逐项匹配。该分析在查看学习曲线后进行，用于开发诊断。', '',
        '| 分支 | 动作 loss 相对基线 | 高于基线 episodes | 高于基线任务 | 从 5,000 步改善的 episodes |',
        '|---|---|---|---|---|']
    for arm, value in summaries.items():
        lines.append(f'| {arm} | {value["action_loss_vs_baseline_percent"]:+.2f}% | '
            f'{value["higher_loss_episodes_vs_baseline"]}/71 | '
            f'{value["higher_loss_tasks_vs_baseline"]}/10 | '
            f'{value["improved_episodes_from_5000"]}/71 |')
    lines += ['', '辅助目标从 5,000 步到 10,000 步的变化如下。各目标沿用原定义与量纲。', '',
        '| 分支 | 动作 FM | 均匀 Theia cosine loss | 额外辅助目标 |',
        '|---|---|---|---|']
    for arm, value in summaries.items():
        changes = value['changes_from_5000_percent']
        cells = [f'{changes[key]:+.2f}%' if key in changes else 'unavailable'
                 for key in ['mean_action_loss', 'mean_alignment_loss', 'mean_auxiliary_loss']]
        lines.append('| ' + ' | '.join([arm, *cells]) + ' |')
    lines += ['', '动作验证目标、辅助目标和闭环成功率分别记录。固定 20,000 步计划继续执行，控制效果等待直接 rollout。', '',
        '原始验证文件与哈希保存在 validation_10000_snapshot.json，逐 episode 结果保存在 validation_10000_episodes.csv。新增训练更新和 rollout 均为零。', '']
    (BASE / 'validation_10000.md').write_text('\n'.join(lines))
    print(json.dumps(summaries), flush=True)


if __name__ == '__main__':
    main()
