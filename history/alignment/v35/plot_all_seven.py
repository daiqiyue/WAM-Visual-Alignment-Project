"""Plot all seven matched validation histories from the CPU evidence table."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v35_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from v33.common import ROOT, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v35'
STYLES = [
    ('baseline', 'No alignment', '#334155', '-'),
    ('patch', 'Theia patch', '#f97316', '-'),
    ('relation', 'Patch relations', '#dc2626', '-'),
    ('cross_view', 'Cross-view', '#0891b2', '-'),
    ('temporal_stage', 'Temporal stages', '#65a30d', '-'),
    ('weighted', 'Action-weighted patch', '#a16207', '--'),
    ('projected', 'Projected cross-view', '#7c3aed', '--'),
]


def main():
    safe_storage.BASE = BASE
    safe_storage.storage_check(5_000_000)
    source = BASE / 'validation_all_seven.csv'
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(int(row['windows']) == 142 and int(row['episodes']) == 71 for row in rows)
    output = BASE / 'learning_progress'
    assert output.is_symlink() and output.resolve().is_dir()
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout='constrained')
    for arm, label, color, style in STYLES:
        for axis, metric in zip(axes, ['action_loss', 'alignment_loss']):
            selected = sorted([(int(r['step']), float(r['value'])) for r in rows
                               if r['arm'] == arm and r['metric'] == metric])
            if selected:
                axis.plot([p[0] for p in selected], [p[1] for p in selected],
                          label=label, color=color, linestyle=style, linewidth=1.6,
                          marker='o', markersize=2.5)
    for axis, title in zip(axes, ['Action flow-matching loss', 'Theia patch cosine loss']):
        axis.set(title=title, xlabel='Optimizer updates', ylabel='Validation loss')
        axis.set_xticks([0, 5000, 10000, 15000, 20000])
        axis.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x / 1000:g}k' if x else '0'))
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.15)
    axes[0].legend(fontsize=8, frameon=False)
    figure.suptitle('Clean LIBERO-10: 71 held-out episodes / 142 fixed windows', fontsize=12)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / f'all_seven_validation.{suffix}', dpi=180)
    plt.close(figure)
    write(BASE / 'all_seven_plot.json', dict(status='completed', utc=now(),
        source=str(source), source_sha256=sha(source), script_sha256=sha(__file__),
        points=len(rows), missing_measurements_not_interpolated=True,
        plotting_lines='connect measured checkpoints only', new_rollouts=0,
        artifacts={suffix: sha(output / f'all_seven_validation.{suffix}') for suffix in ['png', 'pdf']}))
    print(json.dumps(dict(status='completed', image=str((output / 'all_seven_validation.png').resolve()))))


if __name__ == '__main__':
    main()
