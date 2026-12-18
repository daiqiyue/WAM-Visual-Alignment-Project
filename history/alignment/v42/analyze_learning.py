"""Measured long-duration curves from15k onward, including all raw points."""
from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v42_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import SHARED, now, write
from v34 import safe_storage
from .train import BASE, ARMS, location
from .prepare_evaluation import pipeline_plan


def main():
    parser = ArgumentParser(); parser.add_argument('--through', type=int, required=True, choices=[30000, 40000, 50000])
    args = parser.parse_args(); identity = pipeline_plan()
    safe_storage.BASE = BASE; safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v42_fullhead_duration' / f'learning_at{args.through}'
    output.mkdir(parents=True, exist_ok=False); (BASE / f'learning_at{args.through}').symlink_to(output, target_is_directory=True)
    figure, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained'); summary = {}
    for arm, label, color in zip(ARMS, ['No alignment', 'Theia H8'], ['#64748b', '#2563eb']):
        admission = json.loads((BASE / f'{arm}_admission.json').read_text())
        folders = [Path(admission['source_folder'])] + [location(arm, n) for n in range(30000, args.through + 1, 10000)]
        rows, validation = [], {}
        for folder in folders:
            rows.extend(json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines())
            for path in sorted(folder.glob('validation_*.json')):
                step = int(path.stem.split('_')[-1]); value = json.loads(path.read_text())
                assert value['episodes'] == 71 and value['windows'] == 142
                if step in validation:
                    assert validation[step] == value
                validation[step] = value
        assert [r['step'] for r in rows] == list(range(15001, args.through + 1))
        columns = ['step', 'sample', 'episode_index', 'task_index', 'action_loss', 'alignment_loss', 'video_loss']
        with (output / (arm + '_raw_train_from15001.csv')).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows({k: r[k] for k in columns} for r in rows)
        points = [dict(step=step, action_FM=value['mean_action_loss'], auxiliary_cosine_loss=value.get('mean_alignment_loss'))
            for step, value in sorted(validation.items())]
        with (output / (arm + '_validation_from15000.csv')).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(points[0])); writer.writeheader(); writer.writerows(points)
        for axis, field in zip(axes[0], ['action_loss', 'video_loss', 'alignment_loss']):
            if field == 'alignment_loss' and arm == ARMS[0]:
                continue
            measured = [r for r in rows if r[field] is not None]
            axis.plot([r['step'] for r in measured], [r[field] for r in measured], color=color, alpha=.12, lw=.3)
            if len(measured) >= 100:
                axis.plot([r['step'] for r in measured][99:], np.convolve([r[field] for r in measured], np.ones(100)/100, mode='valid'), color=color, lw=1, label=label)
        axes[1, 0].plot([p['step'] for p in points], [p['action_FM'] for p in points], 'o-', ms=3, color=color, label=label)
        if arm == ARMS[1]:
            axes[1, 1].plot([p['step'] for p in points], [p['auxiliary_cosine_loss'] for p in points], 'o-', ms=3, color=color)
        summary[arm] = dict(main_logged_updates=len(rows), original_training_points_before15001='see preservedv37/v38 curves', validation_points=points)
    for axis, title in zip(axes[0], ['Action train / FM', 'Video train / FM', 'Theia train / cosine loss']):
        axis.set(title=title, xlabel='Optimizer updates', ylabel='Loss')
    axes[1, 0].set(title='Action validation /142 windows', xlabel='Optimizer updates', ylabel='FM loss')
    axes[1, 1].set(title='Theia validation /142 windows', xlabel='Optimizer updates', ylabel='Cosine loss')
    axes[1, 2].axis('off'); axes[1, 2].text(.05, .9,
        'Same architecture / original C0 lineage\n308 clean training episodes\n71 held-out episodes /142windows\nRaw points from15k onward\nQualification updates excluded\nVideo validation unavailable\nNo OOD claim from losses', va='top', fontsize=10)
    axes[0, 0].legend(fontsize=8); axes[1, 0].legend(fontsize=8)
    for axis in axes.flat: axis.spines[['top', 'right']].set_visible(False)
    figure.suptitle(f'Matched full-random native actor · 15k to{args.through:,} actual updates · raw points +100-update guide')
    for suffix in ['png', 'pdf']: figure.savefig(output / ('curves.' + suffix), dpi=160)
    plt.close(figure)
    write(output / 'summary.json', dict(status='completed', utc=now(), through=args.through, pipeline_plan_sha256=identity['identity_sha256'], arms=summary))
    (BASE / 'learning_progress.md').write_text(f'# 实际15k→{args.through}学习曲线\n\n[曲线](learning_at{args.through}/curves.png) · [原始点和验证统计](learning_at{args.through}/summary.json)\n\n15k之前的原始曲线保留在v37/v38。资格更新不计主训练，所有真实验证点保留；视频验证未测。loss下降不是闭环收益。\n')


if __name__ == '__main__':
    main()
