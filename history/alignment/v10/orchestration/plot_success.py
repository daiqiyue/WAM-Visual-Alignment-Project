"""Plot only an actually complete, paired40-case development comparison."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v10.evaluation.learning import figures_dir

BASE = Path(__file__).resolve().parents[1]


def main():
    source = BASE / 'evaluation/evidence/closedloop_summary.json'
    data = json.loads(source.read_text())
    assert data['status'] == 'completed40_valid_new_trials'
    assert data['new_valid_trials'] == 40 and data['new_initial_pairs_verified'] == 80
    groups = ['Clean', 'OOD', 'Light', 'Background', 'Sensor']
    models = [('no_alignment', 'No alignment', '#7b7b7b'),
              ('Theia_H8', 'Theia H8', '#377eb8'), ('Theia_H17', 'Theia H17', '#e67e22')]
    values = []
    for model, _, _ in models:
        rows = [next(r for r in data['summary'] if r['model'] == model and r['group'] == group) for group in groups]
        assert all(r['completed'] == r['planned'] == (30 if group == 'OOD' else 10) for r, group in zip(rows, groups))
        values.append([100 * r['successes'] / r['completed'] for r in rows])
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    x = np.arange(len(groups)); width = .24
    for offset, (model, title, color), rates in zip([-width, 0, width], models, values):
        bars = ax.bar(x + offset, rates, width, label=title, color=color)
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in rates], fontsize=8, padding=3)
    ax.set_xticks(x, groups); ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 20), [f'{i}%' for i in range(0, 101, 20)])
    ax.set_ylabel('Success rate'); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.13), ncol=3, frameon=False)
    fig.suptitle('Seed 0 | matched 2,000 updates | exposed development subset', fontsize=12)
    destination = figures_dir(); outputs = {}
    for ext in ['png', 'pdf']:
        path = destination / f'success_rate_matched2000.{ext}'
        fig.savefig(path, dpi=180); outputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)
    proof = dict(status='plotted_actual_complete40_with_both_reused_controls',
                 new_trials=40, reused_trials=80, paired_starts_verified=80,
                 scope='single seed;10 clean and30 Plus per model; not full LIBERO-Plus',
                 source_summary_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), output_sha256=outputs)
    (BASE / 'evaluation/evidence/success_figures.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
