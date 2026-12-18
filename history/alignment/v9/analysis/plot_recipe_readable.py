"""Readable presentation variant; preserve the original figure and its hashes."""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from v9.evaluation.plot_completed_comparison import validate_table

BASE = Path(__file__).resolve().parent
TRAIN = BASE.parent
ROOT = TRAIN.parents[1]


def main():
    evidence = TRAIN/'evaluation/evidence/recipe_comparison.json'
    d = json.loads(evidence.read_text())
    assert d['status'] == 'completed' and d['verified_cross_recipe_pairs'] == 80
    source = TRAIN/'evaluation/recipe_success_summary.csv'
    with source.open(newline='') as stream:
        lookup = validate_table(list(csv.DictReader(stream)))
    destination = TRAIN/'figures'
    assert destination.is_symlink()
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    for ax, group, title in zip(axes, ['clean', 'plus'], ['Clean', 'OOD overall']):
        for j, (mode, label, color) in enumerate(zip(
                ['augmentation_only', 'memory_consistency'],
                ['No consistency', 'Memory consistency'], ['#888888', '#3182bd'])):
            ys = [100*float(lookup[r, mode, group]['success_rate'])
                  for r in ['v8_original', 'v9_coverage']]
            bars = ax.bar(np.arange(2)+(j-.5)*.34, ys, width=.32, label=label, color=color)
            ax.bar_label(bars, labels=[f'{round(y, 1):g}%' for y in ys], padding=3, fontsize=9)
        ax.set_xticks([0, 1], ['Original\naugmentation', 'Expanded\ncoverage'], fontsize=10)
        ax.set_title(title)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Success rate (%)')
    axes[0].legend(loc='upper center', bbox_to_anchor=(1.1, 1.27),
                   ncol=2, frameon=False, fontsize=10)
    fig.suptitle('2,000 updates | Single-seed exposed development subset', fontsize=10, y=-.01)
    fig.tight_layout()
    files = {}
    for ext in ['png', 'pdf']:
        p = destination/f'success_rate_recipe_comparison2000_readable.{ext}'
        assert not p.exists(), 'Preserve previous snapshots'
        fig.savefig(p, dpi=180, bbox_inches='tight')
        files[str(p.resolve())] = hashlib.sha256(p.read_bytes()).hexdigest()
    plt.close(fig)
    proof = dict(status='completed_actual_results_readable_variant',
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [source, evidence, Path(__file__)]},
        figures_sha256=files, original_figures_preserved=True, new_policy_runs=0)
    (BASE/'evidence/readable_recipe_figures.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
