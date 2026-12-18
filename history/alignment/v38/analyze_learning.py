"""Show measured updates and validation scopes without mixing20/142 windows."""
from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path

import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v38_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from v33.common import ROOT, SHARED, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v38'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v38_theia_full_head'
OLD = ROOT / 'alignment/v6/outputs'


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser()
    parser.add_argument('--through', type=int, choices=[5000, 10000, 15000, 20000], required=True)
    args = parser.parse_args()
    alias = BASE / f'learning_at{args.through}'
    assert not alias.exists(), 'Preserve each measured learning snapshot'
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    old_paths = [OLD / 'full_data500_attempt0/agra_theia/seed0']
    rows = [row for path in old_paths for row in read_rows(path / 'updates.jsonl')]
    segments = []
    for endpoint in [5000, 10000, 15000, 20000]:
        if endpoint > args.through:
            continue
        proof = json.loads((BASE / f'endpoint_{endpoint}_verified.json').read_text())
        assert proof['status'] == 'completed' and proof['target'] == endpoint
        path = BASE / 'outputs' / f'theia{endpoint}_attempt0/agra_theia/seed0'
        rows.extend(read_rows(path / 'updates.jsonl'))
        segments.append(path)
    assert [row['step'] for row in rows] == list(range(1, args.through + 1))
    assert all(np.isfinite(row['action_loss']) and np.isfinite(row['alignment_loss']) for row in rows)
    validation_rows = []
    for directory in old_paths:
        for path in sorted(directory.glob('validation_*.json')):
            point = json.loads(path.read_text())
            assert point['windows'] == 20 and point['episodes'] == 10
            validation_rows.append(dict(step=int(path.stem.split('_')[-1]), windows=20, episodes=10,
                action_FM_loss=point['mean_action_loss'], alignment_cosine_loss=point['mean_alignment_loss'], source=str(path), sha256=sha(path)))
    new_paths = segments or [BASE / 'outputs/theia5000_attempt0/agra_theia/seed0']
    for directory in new_paths:
        for path in sorted(directory.glob('validation_*.json')):
            step = int(path.stem.split('_')[-1])
            if step > args.through:
                continue
            point = json.loads(path.read_text())
            assert point['windows'] == 142 and point['episodes'] == 71
            validation_rows.append(dict(step=step, windows=142, episodes=71,
                action_FM_loss=point['mean_action_loss'], alignment_cosine_loss=point['mean_alignment_loss'], source=str(path), sha256=sha(path)))
    assert any(row['windows'] == 142 and row['step'] == args.through for row in validation_rows)
    # Boundary duplicate measurements are kept, including any actual difference.
    validation_rows.sort(key=lambda row: (row['windows'], row['step'], row['source']))
    output = ASSETS / f'learning_at{args.through}'
    output.mkdir(parents=True, exist_ok=False)
    alias.symlink_to(output, target_is_directory=True)
    save_csv(output / 'raw_updates.csv', [{key: row[key] for key in
        ['step', 'sample', 'task_index', 'episode_index', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']}
        for row in rows])
    save_csv(output / 'validation.csv', validation_rows)
    figure, grid = plt.subplots(2, 3, figsize=(12, 6.5), layout='constrained')
    axes = grid.ravel()
    steps = np.asarray([row['step'] for row in rows])
    for axis, field, label in zip(axes[:3], ['action_loss', 'video_loss', 'alignment_loss'], ['Action FM', 'Video FM', 'Theia cosine alignment']):
        values = np.asarray([np.nan if row[field] is None else row[field] for row in rows])
        axis.scatter(steps, values, s=2, alpha=.12, color='#64748b', label='Raw batch1')
        for start in range(0, len(values), 100):
            subset = values[start:start + 100]
            if np.isfinite(subset).any():
                axis.scatter([steps[start:start + 100].mean()], [np.nanmean(subset)],
                    s=7, color='#2563eb')
        axis.set(title=label, xlabel='Optimizer updates', ylabel='Loss', yscale='log')
        axis.spines[['top', 'right']].set_visible(False)
    for windows, color in [(20, '#94a3b8'), (142, '#dc2626')]:
        selected = [point for point in validation_rows if point['windows'] == windows]
        axes[3].plot([point['step'] for point in selected], [point['action_FM_loss'] for point in selected],
            'o-', ms=3, color=color, label=f'{windows} fixed windows')
        axes[4].plot([point['step'] for point in selected], [point['alignment_cosine_loss'] for point in selected],
            'o-', ms=3, color=color, label=f'{windows} fixed windows')
    axes[3].set(title='Episode-disjoint action validation', xlabel='Optimizer updates', ylabel='FM loss', yscale='log')
    axes[4].set(title='Episode-disjoint Theia validation', xlabel='Optimizer updates', ylabel='Cosine loss', yscale='log')
    for axis in axes[3:5]:
        axis.legend(fontsize=8)
        axis.spines[['top', 'right']].set_visible(False)
    axes[5].axis('off')
    axes[5].text(0, .9, 'Raw points retained\n100-update means are guides only\n20/142-window scopes kept separate\n71 held-out episodes /142 windows\nNo OOD-success or convergence claim', va='top', fontsize=10)
    figure.suptitle('Full scratch action head · clean LIBERO-10 · Theia H8 cosine0.1', fontsize=11)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('curves.' + suffix), dpi=160)
    plt.close(figure)
    summary = dict(status='completed', utc=now(), through=args.through, optimizer_updates=len(rows),
        validation=validation_rows, train_episodes=len({row['episode_index'] for row in rows}),
        train_windows=len({row['sample'] for row in rows}), teacher='frozen Theia CDiV H8 cosine0.1',
        qualification516_and_restore_updates_excluded=True,
        validation_video_loss='unavailable: validation records action FM and alignment only',
        no_interpolation_or_missing_measurement_imputation=True,
        raw_training_points_retained=True, validation_scopes_not_pooled=True,
        interpretation='Fitting/validation evidence only; convergence and closed-loop adequacy still require review',
        script_sha256=sha(__file__))
    write(output / 'summary.json', summary)
    text = ['# Theia随机动作头的实际学习曲线', '',
        f'本快照仅整理已经核验的{args.through}次累计主更新。恢复资格516和下一步恢复探针均不混入主曲线。', '',
        '灰色为全部原始batch1 loss；蓝点为每100更新的实际均值，仅辅助展示。视频未来无有效标签时留空，不当作零。验证20窗口与142窗口是不同范围，分别画线，不拼成同一均值曲线。边界的重复验证保留原始点，不挑较优值。', '',
        f'实际覆盖{summary["train_episodes"]}个clean训练episodes、{summary["train_windows"]}个不同窗口。142窗口来自71个独立validation episodes。', '',
        '只证明训练/验证目标的实测进展，不能直接称为收敛或OOD控制收益。', '',
        f'[图](learning_at{args.through}/curves.png) · [原始训练点](learning_at{args.through}/raw_updates.csv) · [原始验证点](learning_at{args.through}/validation.csv)', '']
    (BASE / 'training_curves.md').write_text('\n'.join(text))
    print(json.dumps(dict(status='completed', through=args.through, train_episodes=summary['train_episodes'],
        train_windows=summary['train_windows'])), flush=True)


if __name__ == '__main__':
    main()
