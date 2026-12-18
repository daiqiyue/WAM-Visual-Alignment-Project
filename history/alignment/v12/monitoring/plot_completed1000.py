"""Export the complete fixed1000 development comparison, without partial rows."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    base = Path(__file__).resolve().parents[1] / 'budget1000'
    proof = json.loads((base / 'evidence/closedloop_summary.json').read_text())
    assert proof['valid_new_trials'] == 60 and proof['paired_starts_verified'] == 30
    rows = list(csv.DictReader((base / 'closedloop_success_summary.csv').open()))
    groups = ['Clean', 'OOD', 'Light', 'Background', 'Sensor']
    x = np.arange(len(groups)); width = .35
    fig, ax = plt.subplots(figsize=(9.8, 4.5))
    for i, (model, label, color) in enumerate([
        ('Video_memory_consistency', 'Video-memory alignment', '#8893a4'),
        ('Action_readout_consistency', 'Action-readout alignment', '#247d79')]):
        selected = [next(r for r in rows if r['model'] == model and r['group'] == group) for group in groups]
        assert all(r['completed'] == r['planned'] for r in selected)
        values = [float(r['success_rate']) * 100 for r in selected]
        bars = ax.bar(x + (i - .5) * width, values, width, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in values], fontsize=9, padding=3)
    ax.set_xticks(x, ['Clean\n(n=10)', 'OOD\n(n=20)', 'Light\n(n=7)', 'Background\n(n=6)', 'Sensor\n(n=7)'])
    ax.set_ylim(0, 115); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel('Success rate (%)')
    ax.set_title('Matched 1,000-update policies: completed development rollouts')
    ax.spines[['top', 'right']].set_visible(False); ax.set_axisbelow(True); ax.grid(axis='y', alpha=.18)
    ax.legend(loc='upper right', frameon=False, fontsize=9)
    fig.text(.5, .02, 'One training seed; exposed LIBERO-10 / LIBERO-Plus subset. OOD gain: +5 pp; descriptive interval: [-10, +20] pp.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=[0, .055, 1, 1])
    folder = base / 'figures'
    assert 'ice-shared' in str(folder.resolve())
    for suffix in ['png', 'pdf']:
        path = folder / f'comparison_completed1000.{suffix}'
        assert not path.exists(); fig.savefig(path, dpi=170)
    plt.close(fig)
    print(str(folder / 'comparison_completed1000.png'))


if __name__ == '__main__':
    main()
