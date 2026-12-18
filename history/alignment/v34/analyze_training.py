"""CPU learning curves from actual logs, with validation cohorts kept explicit."""
import csv
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v34_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .common import ASSETS, BASE, ROOT, load_plan, now, sha, storage_check, write
from .execution import segment_rows

ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage', 'weighted']
LABELS = ['No alignment', 'Theia patch', 'Patch relations', 'Cross-view', 'Temporal stages', 'Action-weighted Theia']
COLORS = ['#64748b', '#94a3b8', '#2563eb', '#0d9488', '#ea580c', '#9333ea']


def lines(path):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    complete, _, pending = raw.rpartition(b'\n')
    # Updates are appended during training. A partial final line is not a measurement.
    return [json.loads(row) for row in complete.splitlines() if row.strip()]


def table(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    plan = load_plan('training_plan.json')
    storage_check(20_000_000)
    output = ASSETS / 'learning_progress'
    output.mkdir(parents=True, exist_ok=True)
    alias = BASE / 'learning_progress'
    if not alias.exists():
        alias.symlink_to(output, target_is_directory=True)
    aggregate = []
    legacy_validation = []
    summaries = {}
    series = {}
    for arm in ARMS:
        training = []
        if arm != 'weighted':
            old_log = Path(plan['historical_training_logs'][arm])
            training = lines(old_log)
            assert [row['step'] for row in training] == list(range(1, 2001))
            for value in lines(old_log.with_name('validation_curve.jsonl')):
                legacy_validation.append(dict(arm=arm, **value))
        mode = 'warm_baseline' if arm == 'baseline' else 'warm_theia'
        validation = {}
        observed_duplicates = []
        for stop in [5000, 10000, 15000, 20000]:
            training.extend(segment_rows(arm, stop))
            for value in segment_rows(arm, stop, 'validation_curve.jsonl'):
                assert value['windows'] == 142 and value['episodes'] == 71
                step = value['step']
                if step in validation:
                    assert validation[step] == value, ('Restored validation differs', arm, step)
                    observed_duplicates.append(step)
                validation[step] = value
        if training:
            assert [row['step'] for row in training] == list(range(1, training[-1]['step'] + 1))
            for row in training:
                assert np.isfinite(row['action_loss'])
                assert row['video_loss'] is None or np.isfinite(row['video_loss'])
        measured = sorted(validation.values(), key=lambda row: row['step'])
        for value in measured:
            for metric in ['action_loss', 'alignment_loss', 'auxiliary_loss']:
                key = 'mean_' + metric
                if key in value:
                    assert np.isfinite(value[key]), (arm, value['step'], key, value[key])
                    aggregate.append(dict(arm=arm, step=value['step'], metric=metric,
                        value=value[key], windows=142, episodes=71))
        summaries[arm] = dict(actual_logged_updates=training[-1]['step'] if training else 0,
            historical_updates_reused=2000 if arm != 'weighted' else 0,
            new_logged_updates=len(training) - (2000 if arm != 'weighted' else 0),
            current_validation=measured[-1] if measured else None,
            restored_validation_identical_steps=observed_duplicates,
            valid_video_updates=sum(row['video_loss'] is not None for row in training),
            masked_video_updates=sum(row['video_loss'] is None for row in training),
            recorded_update_seconds=sum(row['seconds'] for row in training),
            timing_scope='update function only; excludes sample loading and Slurm/model setup',
            training_peak_bytes=max([row['peak_allocated_bytes'] for row in training], default=None))
        series[arm] = dict(training=training, validation=measured)
    table(output / 'validation_142.csv', aggregate, ['arm', 'step', 'metric', 'value', 'windows', 'episodes'])
    write(output / 'legacy_validation.json', legacy_validation)
    figure, axes = plt.subplots(6, 3, figsize=(14, 18), layout='constrained')
    for row_index, (arm, label, color) in enumerate(zip(ARMS, LABELS, COLORS)):
        training, validation = series[arm]['training'], series[arm]['validation']
        for column, field in enumerate(['action_loss', 'alignment_loss', 'auxiliary_loss']):
            axis = axes[row_index, column]
            if column == 1:
                values = [row.get('uniform_alignment_loss', row['alignment_loss']) for row in training]
            elif column == 2 and arm == 'weighted':
                values = [row['alignment_loss'] for row in training]
            else:
                values = [row.get(field) for row in training]
            available = [(row['step'], value) for row, value in zip(training, values) if value is not None]
            if available and not (arm == 'baseline' and column > 0):
                x, y = np.array(available).T
                axis.plot(x, y, color=color, alpha=.2 if len(y) >= 100 else .7, linewidth=.5, label='Train raw')
                if len(y) >= 100:
                    axis.plot(x[99:], np.convolve(y, np.ones(100) / 100, mode='valid'),
                              color=color, linewidth=1.3, label='Train 100-update mean')
                if not (column == 2 and arm == 'weighted'):
                    points = [(value['step'], value['mean_' + field]) for value in validation if 'mean_' + field in value]
                    if points:
                        vx, vy = np.array(points).T
                        axis.plot(vx, vy, 'ko-', markersize=3, linewidth=1, label='142-window validation')
            else:
                axis.text(.5, .5, 'Not run' if not training else 'Objective absent', ha='center', va='center', transform=axis.transAxes)
            title = ['Action FM', 'Uniform Theia cosine loss', 'Method auxiliary loss'][column]
            if column == 2 and arm == 'weighted':
                title = 'Optimized weighted Theia loss'
            axis.set_title(label + '\n' + title, fontsize=10)
            axis.set_xlabel('Total optimizer updates', fontsize=8)
            axis.tick_params(labelsize=8)
            axis.spines[['top', 'right']].set_visible(False)
            if column == 0 and training:
                axis.set_yscale('log')
            if row_index == 0 and column == 0:
                axis.legend(fontsize=7)
    figure.suptitle('Clean LIBERO-10 only · raw training points and fixed 142-window validation\nMethod auxiliary objectives have different units.', fontsize=12)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / f'learning_curves.{suffix}', dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for arm, label, color in zip(ARMS, LABELS, COLORS):
        for axis, metric in zip(axes, ['mean_action_loss', 'mean_alignment_loss']):
            rows = [row for row in series[arm]['validation'] if metric in row]
            if rows:
                axis.plot([row['step'] for row in rows], [row[metric] for row in rows], 'o-', label=label, color=color, markersize=4)
    for axis, title in zip(axes, ['Action FM', 'Uniform Theia cosine loss']):
        axis.set_title(title)
        axis.set_xlabel('Total optimizer updates')
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].legend(fontsize=7)
    figure.suptitle('Same 71 held-out episodes · 142 fixed windows')
    for suffix in ['png', 'pdf']:
        figure.savefig(output / f'validation_comparison.{suffix}', dpi=160)
    plt.close(figure)
    document = ['# 实际学习进展', '', f'生成时间为 {now()}。', '',
        '训练曲线保留实际原始点，100 步移动平均用于辅助阅读。验证曲线统一采用 71 个保留 episodes 的 142 个固定窗口。历史 20 窗验证单独保存在 legacy_validation.json。', '',
        '| 分支 | 累计实际日志步数 | 本轮新增日志步数 | 最近 142 窗验证动作 loss |', '|---|---|---|---|']
    for arm, label in zip(ARMS, LABELS):
        values = summaries[arm]
        metric = values['current_validation']['mean_action_loss'] if values['current_validation'] else None
        display = f'{metric:.6f}' if metric is not None else 'unavailable'
        document.append(f"| {label} | {values['actual_logged_updates']} | {values['new_logged_updates']} | {display} |")
    document.extend(['', '不同方法的额外辅助损失具有各自量纲。加权分支另行保存优化所用的加权损失与共同的均匀 Theia 读出损失。无效未来窗口对应的视频损失保持缺失。', '',
        '当前图表反映目标拟合进展。OOD 控制效果需要固定端点的直接闭环评测。', '',
        '[训练曲线](learning_progress/learning_curves.png) · [共同验证曲线](learning_progress/validation_comparison.png) · [全部验证数值](learning_progress/validation_142.csv)'])
    (BASE / 'learning_progress.md').write_text('\n'.join(document) + '\n')
    write(output / 'summary.json', dict(updated_utc=now(), plan_sha256=plan['identity_sha256'], arms=summaries))
    write(output / 'artifact_hashes.json', {path.name: sha(path) for path in sorted(output.iterdir()) if path.name != 'artifact_hashes.json'})
    print(json.dumps({arm: values['actual_logged_updates'] for arm, values in summaries.items()}))


if __name__ == '__main__':
    main()
