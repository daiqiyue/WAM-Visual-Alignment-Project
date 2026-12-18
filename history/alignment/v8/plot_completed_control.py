"""Plot completed development counts; no policy execution or extra trials."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent


def main():
    complete = json.loads((BASE / 'evidence/reference_comparison.json').read_text())
    assert complete['status'] == 'completed' and complete['valid'] == 120
    source = BASE / 'reference_success_summary.csv'
    rows = list(csv.DictReader(source.open()))
    lookup = {(r['mode'], r['group']): r for r in rows}
    modes = ['warm_baseline', 'augmentation_only', 'memory_consistency']
    labels = ['Prior no-augmentation reference', 'Augmentation only', 'Memory consistency']
    groups = ['clean', 'plus', 'Light Conditions', 'Background Textures', 'Sensor Noise']
    names = ['Clean', 'OOD total', 'Lighting', 'Background', 'Sensor noise']
    colors = ['#aaaaaa', '#377eb8', '#39a66c']
    dest = BASE / 'figures'
    assert dest.is_symlink() and 'ice-shared' in str(dest.resolve())
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(groups))
    for i, (mode, label, color) in enumerate(zip(modes, labels, colors)):
        chosen = [lookup[mode, group] for group in groups]
        assert all(r['completed'] == r['planned'] for r in chosen)
        values = [100 * int(r['successes']) / int(r['completed']) for r in chosen]
        bars = ax.bar(x + (i - 1) * .25, values, .23, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in values], padding=3, fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 115)
    ax.set_ylabel('Success rate (%)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.12), ncol=3, fontsize=8, frameon=False)
    fig.suptitle('2000-step warm-start policies, seed 0 | exposed development subset', fontsize=12)
    fig.text(.5, .015, '10 clean + 30 OOD cases per policy; prior reference reuses existing trials. Not full LIBERO-Plus.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .96))
    files = []
    for ext in ['png', 'pdf']:
        path = dest / f'completed_success_rate.{ext}'
        assert not path.exists(), 'Keep completed figure snapshots immutable'
        fig.savefig(path, dpi=180, bbox_inches='tight')
        files.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    plt.close(fig)
    result = dict(status='completed', new_rollouts=0, new_GPU_computation=False,
                  source_csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  source_evidence='reference_comparison.json', figures=files,
                  contrast='memory consistency vs augmentation only isolates added loss; prior reference also differs augmentation/objective/compute')
    (BASE / 'evidence/completed_success_figure.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(status='completed', figures=len(files))))


if __name__ == '__main__':
    main()
