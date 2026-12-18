"""Full real learning curves for both obligatory-P arms, no interpolated data."""
from argparse import ArgumentParser
import csv
import json
import os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v39_continuation_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import SHARED, now, write
from v34 import safe_storage
from v39.runtime import ARMS
from v33.common import ROOT
BASE = ROOT / 'alignment/v46'
from v39.train import location as original_location
from v39.continue_train import location as old_location
from .train import location, continuation_plan


def main():
    parser = ArgumentParser()
    parser.add_argument('--through', required=True, type=int, choices=[30000, 40000, 50000])
    args = parser.parse_args()
    identity = continuation_plan()
    safe_storage.BASE = BASE; safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v46_semantic_bottleneck_duration' / f'learning_at{args.through}'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / f'learning_at{args.through}').symlink_to(output, target_is_directory=True)
    figure, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    summary = {}
    for arm, label, color in zip(ARMS, ['No alignment / same P', 'Theia / same P'], ['#64748b', '#2563eb']):
        folders = [original_location(arm, 'train5000')] + [old_location(arm, step) for step in [10000,15000,20000]] + [location(arm, step) for step in range(30000, args.through + 1, 10000)]
        rows, validation = [], {}
        for folder in folders:
            rows.extend(json.loads(x) for x in (folder / 'updates.jsonl').read_text().splitlines())
            for path in sorted(folder.glob('validation_*.json')):
                step = int(path.stem.split('_')[-1]); value = json.loads(path.read_text())
                assert value['episodes'] == 71 and value['windows'] == 142
                if step in validation:
                    assert validation[step] == value
                validation[step] = value
        assert [r['step'] for r in rows] == list(range(1, args.through + 1))
        with (output / (arm + '_raw_train.csv')).open('w') as stream:
            columns = ['step', 'sample', 'episode_index', 'task_index', 'action_loss', 'alignment_loss', 'video_loss']
            writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
            writer.writerows({k: r[k] for k in columns} for r in rows)
        points = [dict(step=step, action_loss=value['mean_action_loss'], alignment_loss=value.get('mean_alignment_loss'),
            validation_episodes=71, validation_windows=142) for step, value in sorted(validation.items())]
        with (output / (arm + '_validation.csv')).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(points[0])); writer.writeheader(); writer.writerows(points)
        for axis, field in zip(axes[0], ['action_loss', 'video_loss', 'alignment_loss']):
            if field == 'alignment_loss' and arm == ARMS[0]:
                continue
            measured = [r for r in rows if r[field] is not None]
            axis.plot([r['step'] for r in measured], [r[field] for r in measured], color=color, alpha=.12, lw=.3)
            if len(measured) >= 100:
                smooth = np.convolve([r[field] for r in measured], np.ones(100)/100, mode='valid')
                axis.plot([r['step'] for r in measured][99:], smooth, color=color, lw=1, label=label)
        axes[1, 0].plot([p['step'] for p in points], [p['action_loss'] for p in points], 'o-', ms=3, color=color, label=label)
        if arm == ARMS[1]:
            axes[1, 1].plot([p['step'] for p in points], [p['alignment_loss'] for p in points], 'o-', ms=3, color=color)
        summary[arm] = dict(updates=len(rows), validation_points=points,
            video_validation='unavailable: not computed by the frozen training core',
            interpretation='training/held-out fitting only; not rollout success')
    for axis, title in zip(axes[0], ['Action train / FM', 'Video train / FM', 'Theia train / cosine loss']):
        axis.set(title=title, xlabel='Optimizer updates', ylabel='Loss')
    axes[1, 0].set(title='Action validation /142 windows', xlabel='Optimizer updates', ylabel='FM loss')
    axes[1, 1].set(title='Theia validation /142 windows', xlabel='Optimizer updates', ylabel='Cosine loss')
    axes[1, 2].axis('off'); axes[1, 2].text(.05, .85,
        '308 clean train episodes\n71 held-out validation episodes\nRaw train points retained\n100-update mean is a guide only\nNo measured video-validation curve\nNo OOD claim from losses', va='top', fontsize=10)
    axes[0, 0].legend(fontsize=8); axes[1, 0].legend(fontsize=8)
    for axis in axes.flat:
        axis.spines[['top', 'right']].set_visible(False)
    figure.suptitle(f'Matched action-visible768P · single seed · actual through {args.through:,} updates')
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('curves.' + suffix), dpi=160)
    plt.close(figure)
    write(output / 'summary.json', dict(status='completed', utc=now(), through=args.through,
        continuation_plan_sha256=identity['identity_sha256'], arms=summary, no_control_claim=True))
    (BASE / 'continuation_training_curves.md').write_text(
        f'# 动作可见P通道：实际{args.through}步学习曲线\n\n'
        f'[全部曲线](learning_at{args.through}/curves.png) · [原始点与统计](learning_at{args.through}/summary.json)\n\n'
        '两组从各自独立C0训练路线继续，所有真实训练点保留。71个held-out episodes、142窗口验证；无新增Plus训练数据。视频验证未测，记为unavailable。loss不能代替闭环结果。\n')


if __name__ == '__main__':
    main()
