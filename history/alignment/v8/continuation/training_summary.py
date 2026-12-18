"""CPU plots from inherited2000 and actual continuation logs; no imputed points."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
PARENT = BASE.parent
ROOT = BASE.parents[2]
MODES = ['augmentation_only', 'memory_consistency']
LABELS = ['Augmentation only', 'Memory consistency']
COLORS = ['#777777', '#3182bd']


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    plan = json.loads((PARENT / 'evidence/continuation4000_plan.json').read_text())
    storage = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    dest = Path(storage['assets_root']) / 'generated_data/alignment/v8/continuation/figures'
    dest.mkdir(parents=True, exist_ok=True)
    alias = BASE / 'figures'
    if alias.is_symlink():
        assert alias.resolve() == dest.resolve()
    else:
        assert not alias.exists()
        alias.symlink_to(dest, target_is_directory=True)
    measurements = []
    updates = {}
    states = {}
    source_snapshots = []
    for mode in MODES:
        original = PARENT / 'outputs/full_data2000_attempt0' / mode / 'seed0'
        continued = PARENT / 'outputs' / plan['label'] / mode / 'seed0'
        states[mode] = json.loads((continued / 'status.json').read_text()) if (continued / 'status.json').exists() else None
        for folder in [original, continued]:
            for path in sorted(folder.glob('validation_[0-9]*.json')):
                blob = path.read_bytes()
                value = json.loads(blob)
                measurements.append(dict(mode=mode, step=int(path.stem.split('_')[-1]),
                    action_loss=value['mean_action_loss'], augmented_action_loss=value['mean_augmented_action_loss'],
                    consistency_loss=value['mean_alignment_loss'], windows=value['windows'], episodes=value['episodes'],
                    source=str(path), source_sha256=hashlib.sha256(blob).hexdigest()))
        actual = []
        for folder in [original, continued]:
            path = folder / 'updates.jsonl'
            if not path.exists():
                continue
            blob = path.read_bytes()
            lines = blob.splitlines(keepends=True)
            complete_lines = [line for i, line in enumerate(lines) if line.endswith(b'\n') or i < len(lines) - 1]
            parsed = [json.loads(line) for line in complete_lines]
            actual.extend(parsed)
            source_snapshots.append(dict(path=str(path), read_snapshot_sha256=hashlib.sha256(blob).hexdigest(),
                completed_lines=len(parsed), unterminated_last_line_ignored=bool(lines and not lines[-1].endswith(b'\n'))))
        assert [r['step'] for r in actual] == list(range(1, len(actual) + 1))
        updates[mode] = actual
    measurements.sort(key=lambda r: (r['mode'], r['step']))
    assert len({(r['mode'], r['step']) for r in measurements}) == len(measurements)
    write_csv(BASE / 'training_validation_points.csv', measurements)
    complete = all(s and s['status'] == 'completed' and s['updates_completed'] == 4000 for s in states.values())
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    keys = ['action_loss', 'augmented_action_loss', 'consistency_loss']
    titles = ['Clean action FM', 'Augmented action FM', 'Memory relative MSE']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for mode, label, color in zip(MODES, LABELS, COLORS):
        points = [r for r in measurements if r['mode'] == mode]
        for ax, key, title in zip(axes, keys, titles):
            ax.plot([r['step'] for r in points], [r[key] for r in points], '-o', color=color, label=label)
            ax.set_title(title)
            ax.set_xlabel('Committed optimizer updates')
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Matched continuation to 4000 | ' + ('model components complete' if complete else 'partial') +
                 '\n20 fixed validation windows; markers are measured, lines only connect them', fontsize=11)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(dest / f'validation_loss.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7))
    for mode, label, color in zip(MODES, LABELS, COLORS):
        for ax, key in zip(axes, ['clean_action_loss', 'augmented_action_loss', 'video_loss', 'alignment_loss']):
            actual = [r for r in updates[mode] if r[key] is not None]
            if not actual:
                continue
            xs = np.array([r['step'] for r in actual])
            ys = np.array([r[key] for r in actual])
            ax.scatter(xs, ys, s=1, alpha=.12, color=color, rasterized=True)
            means = [(xs[i:i + 100].mean(), ys[i:i + 100].mean()) for i in range(0, len(xs), 100)]
            ax.plot(*zip(*means), color=color, label=label)
    for ax, title in zip(axes, ['Clean action FM', 'Augmented action FM', 'Clean video FM', 'Memory relative MSE']):
        ax.set_title(title)
        ax.set_xlabel('Committed optimizer updates')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.suptitle('Actual training dots + 100-observation means; inherited 2000 prefix included once', fontsize=11)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(dest / f'training_loss.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    result = dict(status='completed_model_components' if complete else 'partial',
                  scheduler_completion_not_inferred=True, states=states, validation_points=len(measurements),
                  actual_logged_committed_steps={m: len(rows) for m, rows in updates.items()},
                  source_read_snapshots=source_snapshots, inherited_prefix_counted_once=True,
                  smoke_updates_excluded=True, new_rollouts=0, new_GPU_computation=False,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (BASE / 'evidence/training_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Actual4000-step continuation learning progress', '',
             f'Model component state:{result["status"]}; scheduler state is recorded separately by the completion gate.', '',
             'Inherited2000 prefix is included once. Smoke weights/logs are excluded. No additional measurement is interpolated.', '',
             '|Model|Logged committed steps|Latest validation step|CleanFM|AugmentedFM|Memory relativeMSE|',
             '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        latest = max((r for r in measurements if r['mode'] == mode), key=lambda r: r['step'])
        lines.append(f'|{mode}|{len(updates[mode])}|{latest["step"]}|' + '|'.join(f'{latest[k]:.8f}' for k in keys) + '|')
    lines += ['', 'Memory target is the changing clean student memory, not fixed-teacher semantic accuracy. Weight0 control monitors it; method trains with weight.1.',
              'C0 sawlibero_all; post-training isLIBERO10 only.20 windows are10 episodes, not20 independent demonstrations.', '',
              '![Validation](figures/validation_loss.png)', '', '![Training](figures/training_loss.png)', '',
              'Raw source-hashed points:training_validation_points.csv. This report contains no new control outcome.']
    (BASE / 'learning_progress.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status=result['status'], actual_steps=result['actual_logged_committed_steps'], validation_points=len(measurements))))


if __name__ == '__main__':
    main()
