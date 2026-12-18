"""Describe late held-out progress without selecting or changing checkpoints."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics

from v33.common import ROOT, now, sha, write
from v34.execution import output_path

BASE = ROOT / 'alignment/v35'
ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage', 'weighted', 'projected']
INTERVALS = [(10000, 20000), (15000, 20000), (19000, 20000)]


def episode_values(value, field):
    grouped = defaultdict(list)
    for row in value['samples']:
        if field in row:
            grouped[(row['task_index'], row['sample'].split(':')[0])].append(row[field])
    return {key: statistics.mean(items) for key, items in grouped.items()}


def main():
    measurements, sources, rows, observed = {}, {}, [], []
    reference = None
    for arm in ARMS:
        values = {}
        for stop in [5000, 10000, 15000, 20000]:
            directory = (BASE / 'outputs' / f'projected_full_to{stop:05d}_attempt0/warm_theia/seed0'
                         if arm == 'projected' else output_path(arm, stop))
            for path in sorted(directory.glob('validation_*.json')):
                value = json.loads(path.read_text())
                assert value['windows'] == 142 and value['episodes'] == 71
                keys = [(r['task_index'], r['sample']) for r in value['samples']]
                if reference is None:
                    reference = keys
                assert keys == reference
                step = int(path.stem.split('_')[-1])
                if step in values:
                    assert value == values[step], (arm, step)
                values[step] = value
                sources[str(path)] = sha(path)
        assert 20000 in values
        measurements[arm] = values
        for step, value in sorted(values.items()):
            for key, number in value.items():
                if key.startswith('mean_'):
                    observed.append(dict(arm=arm, step=step, metric=key[5:], value=number,
                                         windows=142, episodes=71))
        for start, end in INTERVALS:
            for field in ['action_loss', 'alignment_loss', 'auxiliary_loss']:
                key = 'mean_' + field
                if start not in values or key not in values[start] or key not in values[end]:
                    continue
                initial, final = values[start][key], values[end][key]
                first = episode_values(values[start], field)
                last = episode_values(values[end], field)
                assert first.keys() == last.keys() and len(first) == 71
                differences = [last[k] - first[k] for k in first]
                rows.append(dict(arm=arm, metric=field, start_step=start, end_step=end,
                    start=initial, end=final, relative_change_percent=100 * (final / initial - 1),
                    episodes_improved=sum(d < 0 for d in differences),
                    episodes_worsened=sum(d > 0 for d in differences),
                    episodes_unchanged=sum(d == 0 for d in differences)))
    for name, items in [('late_progress', rows), ('validation_all_seven', observed)]:
        with (BASE / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    report = dict(status='completed', utc=now(), script_sha256=sha(__file__),
        intervals_fixed_before_analysis=INTERVALS, rows=rows, source_sha256=sources,
        validation_windows=142, validation_episodes=71, additional_gpu_hours=0,
        additional_optimizer_updates=0, additional_rollouts=0,
        checkpoint_selection='unchanged prelocked 20000-step endpoints',
        limitations=['one seed', 'same fixed validation windows over time',
                     'descriptive trends do not prove convergence or OOD control benefit',
                     'missing metrics remain unavailable',
                     'auxiliary losses have different units and are not ranked across methods'])
    write(BASE / 'training_sufficiency_20000.json', report)
    text = ['# 20,000 步训练后的验证进展', '',
        f'分析时间：{report["utc"]}。读取既有日志，新增训练、GPU 计算和 rollout 均为零。', '',
        '七个模型使用完全相同的 71 个保留 episodes、142 个固定验证窗口。区间统一为 10k→20k、15k→20k、19k→20k，分析没有改变预锁定的 20k 评测端点。', '',
        '下表负百分比表示 loss 下降；episode 数以两个窗口的均值比较，不能将窗口或检查点当作独立示范。', '',
        '| 设置 | 动作 loss 10k→20k | 动作 loss 15k→20k | 动作 loss 19k→20k | 15k→20k 改善/退化 episodes |',
        '|---|---|---|---|---|']
    for arm in ARMS:
        selected = {(r['start_step'], r['metric']): r for r in rows if r['arm'] == arm}
        cells = [f'{selected[(start, "action_loss")]["relative_change_percent"]:+.2f}%'
                 if (start, 'action_loss') in selected else 'unavailable' for start in [10000, 15000, 19000]]
        pair = selected.get((15000, 'action_loss'))
        cells.append(f'{pair["episodes_improved"]}/{pair["episodes_worsened"]}' if pair else 'unavailable')
        text.append('| ' + ' | '.join([arm, *cells]) + ' |')
    text += ['', '| 设置 | 目标 | 15k→20k loss 变化 | 19k→20k loss 变化 |', '|---|---|---|---|']
    for arm in ARMS:
        for field in ['alignment_loss', 'auxiliary_loss']:
            selected = {r['start_step']: r for r in rows if r['arm'] == arm and r['metric'] == field}
            if selected:
                cells = [f'{selected[start]["relative_change_percent"]:+.2f}%' if start in selected
                         else 'unavailable' for start in [15000, 19000]]
                text.append('| ' + ' | '.join([arm, field, *cells]) + ' |')
    text += ['', '从已有数据看，视觉目标在后期仍有进展，不能称为完全收敛；动作验证拟合缺少一致的后期改善。两者需要分开判断。关系蒸馏的动作 loss 从 10k 到 20k 下降约 5%，最后 5k 的净变化却接近零；跨视角与阶段方法最后 5k 的动作 loss 反而略升。这些描述不构成严格的平台期检验。', '', '这些数值分别回答动作拟合与视觉目标在后期是否仍变化。它们不证明已达到最优，也不能替代闭环评测。辅助目标之间量纲不同，不按数值横向排名；本表缺失项保持 unavailable。', '',
        '是否继续该路线以固定端点的完整 clean/OOD 配对控制结果为依据。仅因辅助 loss 继续下降，不自动加步数；本次未启动续训，也未启动新融合架构。', '',
        '[全部原始验证点](validation_all_seven.csv) · [逐区间与 episode 计数](late_progress.csv) · [来源哈希](training_sufficiency_20000.json) · [既有六分支曲线](../v34/learning_progress.md) · [投影候选曲线](learning_progress.md)', '']
    (BASE / 'training_sufficiency_20000.md').write_text('\n'.join(text))
    print(json.dumps(dict(status='completed', intervals=len(rows), measurements=len(observed),
                         additional_updates=0, additional_rollouts=0)), flush=True)


if __name__ == '__main__':
    main()
