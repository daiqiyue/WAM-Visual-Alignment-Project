"""Plot real candidate losses and matched held-out validation from saved logs."""
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v35_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from v33.common import ROOT, SHARED, now, sha, write
from v34 import safe_storage
from v34.execution import output_path
from v34.analyze_training import lines, table

BASE = ROOT / 'alignment/v35'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v35_action_prioritized_alignment'


def main():
    safe_storage.BASE = BASE
    safe_storage.storage_check(20_000_000)
    output = ASSETS / 'learning_progress'
    output.mkdir(parents=True, exist_ok=True)
    if not (BASE / 'learning_progress').exists():
        (BASE / 'learning_progress').symlink_to(output, target_is_directory=True)
    train, sources, measurements = [], {}, {}
    reference_keys = None
    for arm in ['projected', 'baseline', 'patch', 'cross_view']:
        values = {}
        for stop in [5000, 10000, 15000, 20000]:
            out = BASE / 'outputs' / f'projected_full_to{stop:05d}_attempt0/warm_theia/seed0' if arm == 'projected' else output_path(arm, stop)
            if arm == 'projected':
                train.extend(lines(out / 'updates.jsonl'))
            for path in sorted(out.glob('validation_*.json')):
                value = json.loads(path.read_text())
                assert value['windows'] == 142 and value['episodes'] == 71
                keys = [(row['sample'], row['task_index']) for row in value['samples']]
                if reference_keys is None:
                    reference_keys = keys
                assert keys == reference_keys
                step = int(path.stem.split('_')[-1])
                metrics = {key: item for key, item in value.items() if key != 'samples'}
                if step in values:
                    assert values[step] == metrics
                values[step] = metrics
                sources[str(path)] = sha(path)
        measurements[arm] = values
    assert [row['step'] for row in train] == list(range(1, len(train) + 1))
    records = [dict(arm=arm, step=step, metric=key[5:], value=value,
                    windows=142, episodes=71)
               for arm, values in measurements.items() for step, metrics in sorted(values.items())
               for key, value in metrics.items() if key.startswith('mean_')]
    table(output / 'validation_142.csv', records, ['arm', 'step', 'metric', 'value', 'windows', 'episodes'])
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    for axis, field, title in zip(axes, ['action_loss', 'alignment_loss', 'auxiliary_loss'],
                                 ['Action FM', 'Theia cosine loss', 'Cross-view auxiliary loss']):
        x = np.array([row['step'] for row in train])
        y = np.array([row[field] for row in train])
        axis.plot(x, y, color='#7c3aed', alpha=.18, linewidth=.5, label='Train raw')
        if len(y) >= 100:
            axis.plot(x[99:], np.convolve(y, np.ones(100) / 100, mode='valid'),
                      color='#7c3aed', linewidth=1.2, label='Train 100-update mean')
        points = [(step, values['mean_' + field]) for step, values in sorted(measurements['projected'].items())]
        axis.plot(*np.array(points).T, 'ko-', markersize=3, linewidth=1, label='142-window validation')
        axis.set(title=title, xlabel='Optimizer updates')
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_yscale('log')
    axes[0].legend(fontsize=7)
    figure.suptitle('Action-prioritized projection · clean LIBERO-10')
    for suffix in ['png', 'pdf']:
        figure.savefig(output / f'learning_curves.{suffix}', dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for arm, label, color in [('projected', 'Projected auxiliary', '#7c3aed'),
            ('baseline', 'No alignment', '#475569'), ('patch', 'Theia patch', '#ea580c'),
            ('cross_view', 'Original cross-view', '#0d9488')]:
        for axis, field in zip(axes, ['mean_action_loss', 'mean_alignment_loss']):
            points = [(step, value[field]) for step, value in sorted(measurements[arm].items()) if field in value]
            if points:
                axis.plot(*np.array(points).T, 'o-', label=label, color=color, markersize=3)
    for axis, title in zip(axes, ['Action FM', 'Theia cosine loss']):
        axis.set(title=title, xlabel='Optimizer updates')
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=8)
    figure.suptitle('Same 71 held-out episodes · 142 fixed windows')
    for suffix in ['png', 'pdf']:
        figure.savefig(output / f'validation_comparison.{suffix}', dpi=160)
    plt.close(figure)
    active = np.array([row['projection']['applied_coefficient'] < 0 for row in train])
    summary = dict(utc=now(), status='completed', observed_updates=len(train),
        projection_active_updates=int(active.sum()), projection_active_fraction=float(active.mean()),
        validation={arm: {str(step): value for step, value in values.items()} for arm, values in measurements.items()},
        validation_episodes=71, validation_windows=142, sources=sources, script_sha256=sha(__file__),
        new_rollouts=0, raw_training_source='unchanged updates.jsonl files')
    write(output / 'summary.json', summary)
    document = ['# 投影候选的实际学习曲线', '', f'生成时间为 {summary["utc"]}。', '',
        f'实际记录 {len(train):,} 次更新，{int(active.sum()):,} 次触发投影修正，占 {100 * active.mean():.1f}%。原始训练点完整保留，100 步均值仅用于辅助展示。', '',
        '所有验证点均来自相同的 71 个保留 episodes、142 个固定窗口。缺少的历史控制点保持缺失。发布 C0 见过 libero_all，本轮后训练仅使用 clean LIBERO-10。', '',
        '| 设置 | 最近验证步数 | 动作 FM | Theia cosine loss | 额外辅助 loss |', '|---|---|---|---|---|']
    for arm, values in measurements.items():
        step = max(values)
        value = values[step]
        metrics = [f'{value[key]:.6f}' if key in value else 'unavailable'
                   for key in ['mean_action_loss', 'mean_alignment_loss', 'mean_auxiliary_loss']]
        document.append('| ' + ' | '.join([arm, str(step), *metrics]) + ' |')
    document += ['', '这些指标衡量目标拟合与局部训练行为。固定端点的直接闭环结果仍需评测。', '',
        '[训练曲线](learning_progress/learning_curves.png) · [共同验证曲线](learning_progress/validation_comparison.png) · [全部验证数值](learning_progress/validation_142.csv)', '']
    (BASE / 'learning_progress.md').write_text('\n'.join(document))
    print(json.dumps(dict(status='completed', updates=len(train), projection_active_fraction=float(active.mean()),
        endpoints={arm: values[max(values)] for arm, values in measurements.items()})), flush=True)


if __name__ == '__main__':
    main()
