"""Plot only validation points already produced by the unchanged GPU worker."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
PREVIOUS = BASE.parent / 'native_kv_alignment_followup'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = ArgumentParser()
    parser.add_argument('step', type=int, choices=(11000, 12500))
    last = parser.parse_args().step
    result = read(PREVIOUS / 'training_verified.json')['result']
    old_dirs = [Path(e['path']).parent for e in result['segments']]
    new_dirs = list((BASE / 'training').glob('GPU_7273785_attempt_*'))
    steps = [s for s in (10000, 10016, 11000, 12500) if s <= last]
    low, high = [], []
    for step in steps:
        old = [d / f'validation_{step}.json' for d in old_dirs
               if (d / f'validation_{step}.json').exists()]
        new = [d / f'validation_{step}.json' for d in new_dirs
               if (d / f'validation_{step}.json').exists()]
        assert len(old) == len(new) == 1
        a, b = read(old[0]), read(new[0])
        assert len(a['windows']) == len(b['windows']) == 142
        assert a['episodes'] == b['episodes'] == 71
        assert a['auxiliary_windows'] == b['auxiliary_windows'] == 20
        low.append(a)
        high.append(b)
    out = BASE / 'progress_readback' / f'validation_{last}'
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.25))
    for ax, key, label in zip(axes, ('action_fm', 'action_mae', 'auxiliary'),
             ('Action FM (142 windows)', 'Action MAE (142 windows)', 'Alignment KL (20 windows)')):
        for values, color, name, marker in ((low, '#888888', 'Weight 0.001', 'o'),
                                           (high, '#3974ab', 'Weight 0.01', 's')):
            ax.plot([s - 10000 for s in steps], [v[key] for v in values],
                    color=color, label=name, marker=marker, markersize=4, linewidth=1.4)
        ax.set(xlabel='New optimizer updates', ylabel=label)
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.grid(axis='y', alpha=.16)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f'Interim validation: {last-10000:,} of 5,000 planned updates', fontsize=12)
    fig.text(.5, .025, f'{len(steps)} measured checkpoints; lines are guides. Lower is better. No new closed-loop result yet.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .94))
    for ext in ('png', 'svg'):
        path = out / ('early_validation.' + ext)
        assert not path.exists(), path
        fig.savefig(path, dpi=180)
    plt.close(fig)
    print('Actual measured-point PNG and SVG saved; no model calls.')


if __name__ == '__main__':
    main()
