"""CPU figures from completed, independently paired development measurements."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
MODES = ['augmentation_only', 'memory_consistency']
LABELS = ['No consistency', 'Memory consistency']
COLORS = ['#8c8c8c', '#3182bd']


def main():
    evidence_path = BASE / 'evidence/stage_comparison.json'
    evidence = json.loads(evidence_path.read_text())
    assert evidence['status'] == 'completed'
    assert evidence['new4000_trials'] == evidence['verified_cross_stage_pairs'] == 80
    source = BASE / 'stage_success_summary.csv'
    rows = list(csv.DictReader(source.open()))
    lookup = {(int(r['step']), r['mode'], r['group']): r for r in rows}
    groups = ['clean', 'plus', 'Light Conditions', 'Background Textures', 'Sensor Noise']
    assert len(lookup) == len(rows) == 20
    for step in [2000, 4000]:
        for mode in MODES:
            for group in groups:
                r = lookup[step, mode, group]
                n = 30 if group == 'plus' else 10
                assert int(r['completed']) == int(r['planned']) == n
                assert 0 <= int(r['successes']) <= n
                assert np.isclose(float(r['success_rate']), int(r['successes']) / n)
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    destination = Path(config['assets_root']) / 'generated_data/alignment/v8/continuation/figures'
    assert (BASE / 'figures').is_symlink()
    assert (BASE / 'figures').resolve() == destination.resolve()
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False})
    files = {}

    def finish(fig, stem):
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            path = destination / f'{stem}.{ext}'
            assert not path.exists(), 'Preserve existing figures: ' + str(path)
            fig.savefig(path, dpi=180, bbox_inches='tight')
            files[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        plt.close(fig)

    def style(ax):
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel('Success rate (%)')
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)

    def draw(ax, xs, ys, offset, label, color):
        bars = ax.bar(xs + offset, ys, width=.32, label=label, color=color)
        ax.bar_label(bars, labels=[f'{round(y, 1):g}%' for y in ys], padding=3, fontsize=9)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    for ax, group, title in zip(axes, ['clean', 'plus'], ['Clean', 'OOD overall']):
        for j, (mode, label, color) in enumerate(zip(MODES, LABELS, COLORS)):
            ys = [100 * float(lookup[step, mode, group]['success_rate'])
                  for step in [2000, 4000]]
            draw(ax, np.arange(2), ys, (j - .5) * .34, label, color)
        ax.set_xticks([0, 1], ['2,000 updates', '4,000 updates'])
        ax.set_title(title)
        style(ax)
    axes[1].set_ylabel('')
    axes[0].legend(loc='upper center', bbox_to_anchor=(1.1, 1.29),
                   ncol=2, frameon=False, fontsize=10)
    fig.suptitle('Single-seed exposed development subset | 10 clean + 30 OOD cases per model',
                 fontsize=10, y=-.015)
    finish(fig, 'success_rate_stage_comparison')

    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    selected = ['clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'plus']
    for j, (mode, label, color) in enumerate(zip(MODES, LABELS, COLORS)):
        ys = [100 * float(lookup[4000, mode, group]['success_rate']) for group in selected]
        draw(ax, np.arange(5), ys, (j - .5) * .34, label, color)
    ax.set_xticks(np.arange(5), ['Clean', 'Lighting', 'Background', 'Sensor noise', 'OOD overall'])
    style(ax)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.27), ncol=2, frameon=False)
    fig.suptitle('4,000 updates | Single-seed LIBERO-10 / LIBERO-Plus development subset',
                 fontsize=11, y=-.015)
    finish(fig, 'success_rate_matched4000')
    sources = [source, evidence_path, BASE / 'evidence/control4000_plan.json', Path(__file__)]
    provenance = dict(status='completed_actual_results_only',
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        figures_sha256=files, reused2000_trials=80, new4000_trials=80,
        independently_verified_cross_stage_pairs=80, new_policy_runs=0,
        scope='Single-seed exposed development subset; descriptive, not full LIBERO-Plus or new final',
        fractions_available_in_csv=True, fractions_displayed=False)
    (BASE / 'evidence/completed_success_figures.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(dict(status=provenance['status'], figure_files=len(files))))


if __name__ == '__main__':
    main()
