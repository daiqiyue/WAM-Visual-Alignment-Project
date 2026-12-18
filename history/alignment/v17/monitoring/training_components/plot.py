"""CPU-only view of every recorded training loss; no model or rollout execution."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert os.environ.get('SLURM_JOB_ID')
    plan = json.loads((HERE / 'plan.json').read_text())
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    assert not (HERE / 'summary.json').exists()
    with (ROOT / plan['training_raw']).open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 30000
    groups = {}
    for row in rows:
        groups.setdefault((int(row['training_seed']), row['model']), []).append(row)
    assert set(groups) == {(s, m) for s in (0, 1, 2) for m in plan['modes']}
    fields = [('action_loss', 'Action FM: clean/aug mean'),
              ('alignment_loss', 'Memory relative MSE: unweighted'),
              ('video_loss', 'Video FM: valid futures')]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = Path(plan['figures'])
    figures.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    bins = []
    raw_counts = []
    for seed in (0, 1, 2):
        for mode, label, color in zip(plan['modes'], ['Augmentation only', '+ Memory alignment'], ['#3578b5', '#e58b2a']):
            part = groups[seed, mode]
            assert [int(r['step']) for r in part] == list(range(1, 5001))
            for column, (field, title) in enumerate(fields):
                ax = axes[seed, column]
                actual = [(int(r['step']), float(r[field])) for r in part if r[field] != '']
                x = np.array([p[0] for p in actual]); y = np.array([p[1] for p in actual])
                assert len(actual) > 0 and np.isfinite(y).all() and (y > 0).all()
                ax.scatter(x, y, s=.6, color=color, alpha=.07, rasterized=True)
                means = []
                for start in range(1, 5001, plan['bin_updates']):
                    end = min(start + plan['bin_updates'] - 1, 5000)
                    selected = (x >= start) & (x <= end)
                    assert selected.any()
                    value = float(y[selected].mean())
                    means.append(((start + end) / 2, value))
                    bins.append(dict(model=mode, training_seed=seed, field=field,
                                     start=start, end=end, measured_count=int(selected.sum()), mean=value))
                ax.plot([m[0] for m in means], [m[1] for m in means], color=color, marker='o', ms=3, label=label)
                raw_counts.append(dict(model=mode, training_seed=seed, field=field, measured_count=len(actual)))
                ax.set_title(f'Seed {seed}: {title}', fontsize=11)
                ax.set_xlabel('Optimizer updates'); ax.grid(alpha=.15)
                ax.spines[['top', 'right']].set_visible(False)
                if field != 'alignment_loss':
                    ax.set_yscale('log'); ax.set_ylabel('Loss (log scale)')
                else:
                    ax.set_ylabel('Loss')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False)
    fig.text(.5, .01, 'Faint points: every actual update. Lines: fixed non-overlapping 200-update means. Training mixtures differ from validation.', ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .04, 1, .95])
    for extension in ['png', 'pdf']:
        fig.savefig(figures / f'training_components.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    with (HERE / 'training_200_update_bins.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(bins[0])); writer.writeheader(); writer.writerows(bins)
    result = dict(status='completed_CPU_all_recorded_training_components',
                  CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  raw_training_rows=len(rows), raw_component_counts=raw_counts,
                  figures=str(figures), bin_updates=200, interpolated_values=0,
                  sources=plan['sources'], new_GPU_jobs=0, new_training=0, new_rollouts=0,
                  AI_visual_review='pending actual inspection', human_reviews=0,
                  limits='No point dropped or used for checkpoint selection; video None values are skipped invalid-future losses. Random noise/data change between updates. Auxiliary training uses a mixture; fixed validation official-optics loss is not the same distribution. Not a success or convergence claim.')
    (HERE / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
