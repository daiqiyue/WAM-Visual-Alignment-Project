"""CPU-only, immutable snapshots of actual v72 main losses (no qualification data)."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_native_anchor_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MAIN = ROOT / 'alignment/v72_native_anchor'
LOCAL = Path(__file__).resolve().parent
SHARED = Path('/path/to/shared')
COLORS = dict(none='#475569', current='#d97706', future='#2563eb')
NAMES = dict(none='No alignment', current='Current target', future='Future target')


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read_jsonl_snapshot(path):
    raw = path.read_bytes()
    # A concurrently appended, incomplete last line is not an observed point.
    complete = raw[:raw.rfind(b'\n') + 1]
    return [json.loads(line) for line in complete.splitlines() if line], {
        'path': str(path), 'captured_bytes': len(raw),
        'complete_prefix_bytes': len(complete),
        'complete_prefix_sha256': digest(complete),
    }


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc)
    label = stamp.strftime('%Y%m%dT%H%M%S%fZ')
    out = SHARED / 'assets/cosmos_visual_alignment/v73_native_evaluation/progress' / label
    rows, validations, sources = [], [], []
    for folder in sorted((MAIN / 'main_outputs').glob('*_attempt0')):
        arm = folder.name.split('_to')[0]
        assert arm in COLORS, folder
        for filename, kind in [('updates.jsonl', 'train'), ('validation_curve.jsonl', 'validation')]:
            path = folder / filename
            if not path.exists():
                continue
            data, provenance = read_jsonl_snapshot(path)
            sources.append(provenance)
            for item in data:
                if kind == 'train':
                    rows.append(dict(arm=arm, segment=folder.name, step=int(item['step']),
                        action_loss=item['action_loss'], video_loss=item['video_loss'],
                        representation_loss=item['representation_loss'],
                        sample=item['sample'], episode_index=item['episode_index'],
                        task_index=item['task_index'], source=str(path)))
                else:
                    assert item['windows'] == 142 and item['episodes'] == 71
                    validations.append(dict(arm=arm, segment=folder.name, step=int(item['step']),
                        action_loss=item['mean_action_loss'],
                        representation_loss=item['mean_representation_loss'],
                        windows=item['windows'], episodes=item['episodes'], source=str(path)))
    # Adjacent segments intentionally remeasure their common boundary.
    # Retain both measurements in CSV; plotting uses later segment only after checking equality.
    unique_val = {}
    for row in validations:
        key = row['arm'], row['step']
        if key in unique_val:
            previous = unique_val[key]
            for metric in ['action_loss', 'representation_loss']:
                assert previous[metric] == row[metric], (key, metric, previous, row)
        unique_val[key] = row
    assert rows, 'No actual main training data; do not draw zero curves.'
    seen = {(r['arm'], r['step']) for r in rows}
    assert len(seen) == len(rows), 'Duplicate optimizer update would misrepresent exposure.'
    for r in rows:
        assert np.isfinite([r['action_loss'], r['representation_loss']]).all()
        assert r['video_loss'] is None or np.isfinite(r['video_loss'])
    # Capacity guard is shared with the training/evaluation pipeline; CPU, no model imports.
    import sys
    sys.path.insert(0, str(ROOT / 'alignment'))
    from v34 import safe_storage
    safe_storage.BASE = LOCAL
    capacity = safe_storage.storage_check(20_000_000)
    out.mkdir(parents=True, exist_ok=False)
    for filename, data in [('training_raw.csv', rows), ('validation_raw.csv', validations)]:
        if data:
            with (out / filename).open('x') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    for arm in COLORS:
        selected = sorted([r for r in rows if r['arm'] == arm], key=lambda r: r['step'])
        if selected:
            x = np.array([r['step'] for r in selected])
            for ax, metric in zip(axes[:2], ['action_loss', 'video_loss']):
                y = np.array([np.nan if r[metric] is None else r[metric] for r in selected], dtype=float)
                ax.plot(x, y, color=COLORS[arm], alpha=.15, linewidth=.5)
                if len(y) >= 100:
                    support = np.convolve(np.isfinite(y).astype(float), np.ones(100), mode='valid')
                    sums = np.convolve(np.nan_to_num(y), np.ones(100), mode='valid')
                    mean = np.divide(sums, support, out=np.full_like(sums, np.nan), where=support>0)
                    ax.plot(x[99:], mean,
                        color=COLORS[arm], linewidth=1.6, label=NAMES[arm] + ' (100-step mean)')
                else:
                    ax.plot(x, y, color=COLORS[arm], linewidth=1, label=NAMES[arm])
        points = sorted([v for (a, _), v in unique_val.items() if a == arm], key=lambda r: r['step'])
        if points:
            # Markers only: connecting/smoothing sparse validation would imply unmeasured behavior.
            axes[2].scatter([r['step'] for r in points], [r['action_loss'] for r in points],
                color=COLORS[arm], s=35, label=NAMES[arm], zorder=3)
    for ax, title in zip(axes, ['Training action FM', 'Training video FM', 'Validation action FM (142 windows)']):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Optimizer updates')
        ax.set_ylabel('Loss')
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', color='#e5e7eb', linewidth=.6)
        ax.legend(fontsize=7, frameon=False)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
        ax.set_ylim(bottom=0)
    # Show tiny early validation changes on an honest common zero-based loss scale.
    axes[2].set_ylim(0, 1.1 * max(v['action_loss'] for v in unique_val.values()))
    active = {r['arm'] for r in rows}
    missing = [NAMES[a] for a in COLORS if a not in active]
    note = 'Raw points + trailing 100-update window mean (valid losses); validation markers are measured points only.'
    if missing:
        note += '\nNo main-update observations yet: ' + ', '.join(missing) + '.'
    fig.suptitle('Native-interface V-JEPA2 alignment: observed main progress', fontsize=12)
    fig.supxlabel(note, fontsize=8)
    for suffix in ['png', 'pdf']:
        fig.savefig(out / ('main_losses.' + suffix), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for ax, arm in zip(axes, ['current', 'future']):
        selected = sorted([r for r in rows if r['arm'] == arm], key=lambda r: r['step'])
        if selected:
            x = np.array([r['step'] for r in selected])
            y = np.array([r['representation_loss'] for r in selected])
            ax.plot(x, y, color=COLORS[arm], alpha=.15, linewidth=.5)
            if len(y) >= 100:
                ax.plot(x[99:], np.convolve(y, np.ones(100)/100, mode='valid'),
                    color=COLORS[arm], label='Training (100-update mean)')
        points = sorted([v for (a, _), v in unique_val.items() if a == arm], key=lambda r: r['step'])
        if points:
            ax.scatter([r['step'] for r in points], [r['representation_loss'] for r in points],
                color='#111827', marker='x', label='Validation (142 windows)', zorder=4)
        ax.set(title=NAMES[arm], xlabel='Optimizer updates', ylabel='Unweighted alignment loss')
        ax.set_ylim(bottom=0)
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', color='#e5e7eb', linewidth=.6)
        if selected or points:
            ax.legend(fontsize=8, frameon=False)
        else:
            ax.text(.5, .5, 'Unavailable: no main observations', transform=ax.transAxes, ha='center')
    fig.supxlabel('Smooth L1 + (1 - cosine), averaged over eight readers. Targets differ between panels; compare each to its own start.', fontsize=8)
    for suffix in ['png', 'pdf']:
        fig.savefig(out / ('alignment_losses.' + suffix), dpi=180)
    plt.close(fig)
    counts = {}
    for arm in COLORS:
        train = [r for r in rows if r['arm'] == arm]
        val = sorted([v for (a, _), v in unique_val.items() if a == arm], key=lambda v: v['step'])
        counts[arm] = dict(observed_updates=len(train), last_update=max((r['step'] for r in train), default=None),
            observed_episodes=len({r['sample'].split(':')[0] for r in train}),
            observed_unique_windows=len({r['sample'] for r in train}), validation=val,
            video_loss_unavailable_windows=sum(r['video_loss'] is None for r in train),
            control_successes=None, control_trials=None)
    summary = dict(status='completed_CPU_snapshot', utc=stamp.isoformat(),
        sources=sources, source_script_sha256=digest(Path(__file__).read_bytes()),
        observed=counts, chart=str(out / 'main_losses.png'), alignment_chart=str(out / 'alignment_losses.png'), artifacts=str(out),
        capacity_before_write=capacity, main_only=True, qualification_excluded=True,
        new_training_updates=0, new_scored_rollouts=0, interpolation=False,
        smoothing='training only, trailing100-update arithmetic mean over observed valid losses; raw points retained',
        missing_video_loss='Original trainer skips video objective if future frames invalid; null retained, never zero-imputed.',
        scope='Progress snapshot only; sparse validation cannot establish convergence or control benefit.')
    (out / 'snapshot.json').write_text(json.dumps(summary, indent=2) + '\n')
    LOCAL.mkdir(exist_ok=True)
    (LOCAL / ('snapshot_' + label + '.json')).write_text(json.dumps(summary, indent=2) + '\n')
    (LOCAL / 'latest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(dict(chart=summary['chart'], observed=counts, new_scored_rollouts=0)))


if __name__ == '__main__':
    main()
