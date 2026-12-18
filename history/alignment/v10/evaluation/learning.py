"""CPU plots of actual v7/v10 measurements; no checkpoint inference."""
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
EXPERIMENT = BASE.parent
ROOT = EXPERIMENT.parents[1]
NAMES = ['No alignment', 'Theia H8', 'Theia H17']
COLORS = ['#7b7b7b', '#377eb8', '#e67e22']


def csv_write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def collect():
    folders = [ROOT / 'alignment/v7/outputs/full_data2000_attempt0/warm_baseline/seed0',
               ROOT / 'alignment/v7/outputs/full_data2000_attempt0/warm_theia/seed0',
               EXPERIMENT / 'outputs/H17_full2000_attempt0/warm_theia/seed0']
    training = []; validation = []; status = {}; fixed_keys = None
    for name, out in zip(NAMES, folders):
        records = [json.loads(line) for line in (out / 'updates.jsonl').read_bytes().splitlines(keepends=True) if line.endswith(b'\n')]
        assert [r['step'] for r in records] == list(range(1, len(records) + 1))
        state = json.loads((out / 'status.json').read_text())
        if state['status'] == 'completed': assert len(records) == 2000 and state['updates_completed'] == 2000
        status[name] = dict(state=state['status'], complete_log_updates=len(records),
                            unique_episodes=len({r['episode_index'] for r in records}),
                            unique_windows=len({r['sample'] for r in records}),
                            video_updates=sum(r['video_loss'] is not None for r in records))
        for r in records:
            training.append(dict(model=name, step=r['step'], sample=r['sample'], task_index=r['task_index'],
                                 episode_index=r['episode_index'], action_loss=r['action_loss'],
                                 video_loss=r['video_loss'], alignment_loss=r['alignment_loss'] if name != NAMES[0] else None,
                                 source=str(out / 'updates.jsonl')))
        for path in sorted(out.glob('validation_*.json')):
            match = re.fullmatch(r'validation_(\d+)\.json', path.name)
            if not match: continue
            step = int(match[1]); assert step in [0, 1000, 2000]
            values = json.loads(path.read_text()); keys = [r['sample'] for r in values['samples']]
            if fixed_keys is None: fixed_keys = keys
            assert keys == fixed_keys and values['windows'] == 20 and values['episodes'] == 10
            validation.append(dict(model=name, step=step, action_loss=values['mean_action_loss'],
                                   alignment_loss=values.get('mean_alignment_loss'),
                                   windows=20, episodes=10, source=str(path)))
    return training, validation, status


def figures_dir():
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    target = Path(config['assets_root']) / 'analysis_exports/alignment/v10/evaluation/figures'
    target.mkdir(parents=True, exist_ok=True)
    local = BASE / 'figures'
    if local.is_symlink(): assert local.resolve() == target
    else:
        assert not local.exists(); local.symlink_to(target, target_is_directory=True)
    return local


def main():
    training, validation, status = collect()
    csv_write(BASE / 'training_points.csv', training); csv_write(BASE / 'validation_points.csv', validation)
    figures = figures_dir(); n = status[NAMES[2]]['complete_log_updates']
    suffix = 'completed2000' if status[NAMES[2]]['state'] == 'completed' and n == 2000 else f'partial{n:04d}'
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for name, color in zip(NAMES, COLORS):
        values = [r for r in validation if r['model'] == name]
        axes[0].plot([r['step'] for r in values], [r['action_loss'] for r in values], 'o-', color=color, label=name)
        if name != NAMES[0]:
            axes[1].plot([r['step'] for r in values], [r['alignment_loss'] for r in values], 'o-', color=color, label=name)
    for ax in axes:
        ax.set_xlabel('Optimizer updates'); ax.grid(alpha=.2); ax.legend(fontsize=9); ax.set_xlim(-50, 2050)
    axes[0].set_title('Validation action flow-matching loss')
    axes[1].set_title('Validation Theia alignment (1 - cosine)')
    fig.suptitle(f'Seed 0 | fixed 20 windows / 10 episodes | H17: {status[NAMES[2]]["state"]}, {n}/2000\nMarkers are measurements; no video-validation loss was recorded', fontsize=11)
    for ext in ['png', 'pdf']: fig.savefig(figures / f'validation_loss_{suffix}.{ext}', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, key, title in zip(axes, ['action_loss', 'video_loss', 'alignment_loss'],
                              ['Training action FM', 'Training video FM', 'Training Theia alignment']):
        for name, color in zip(NAMES, COLORS):
            all_rows = [r for r in training if r['model'] == name]
            values = [r for r in all_rows if r[key] is not None]
            if not values: continue
            ax.scatter([r['step'] for r in values], [r[key] for r in values], s=3, alpha=.12, color=color)
            means = []
            for end in range(100, len(all_rows) + 1, 100):
                block = [r[key] for r in all_rows[end-100:end] if r[key] is not None]
                if block: means.append((end, float(np.mean(block))))
            ax.plot([x for x, _ in means], [y for _, y in means], color=color, label=name)
        ax.set_title(title); ax.set_xlabel('Optimizer updates'); ax.grid(alpha=.2); ax.legend(fontsize=9)
    fig.suptitle('Raw dots retained; lines are 100-update block means. Missing video targets are omitted, never zero-filled.', fontsize=10)
    for ext in ['png', 'pdf']: fig.savefig(figures / f'training_loss_{suffix}.{ext}', dpi=170)
    plt.close(fig)
    proof = dict(status='actual_log_measurements_only', H17=status[NAMES[2]], all_training=status,
                 measured_validation_points=validation, video_validation='unavailable',
                 auxiliary_scope='same Theia teacher; current plus first representative future, offsets0/2, two views and original valid mask',
                 figure_suffix=suffix, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (BASE / 'evidence/learning_progress.json').write_text(json.dumps(proof, indent=2) + '\n')
    lines = ['# H17 teacher-layer learning progress', '',
             f'Actual H17 log updates:{n}/2000; status:{status[NAMES[2]]["state"]}. Same original C0, v7 recipe and fixed20 validation windows from10 episodes. C0 previously sawlibero_all; posttraining isLIBERO-10 only.', '',
             '| Model | Step | Action validation FM | Theia validation1-cosine |', '|---|---:|---:|---:|']
    for r in validation:
        align = 'unavailable' if r['alignment_loss'] is None else f'{r["alignment_loss"]:.8f}'
        lines.append(f'|{r["model"]}|{r["step"]}|{r["action_loss"]:.8f}|{align}|')
    lines += ['', f'![Actual validation](figures/validation_loss_{suffix}.png)', f'![Raw training](figures/training_loss_{suffix}.png)', '',
              'Alignment is the existing current/first-future patch loss at RGB offsets0/2, with two camera views and the original validity mask. It is not a metric for every future frame. Video validation is unavailable; only actual training video loss is plotted.',
              'Markers are original measurements and connecting lines do not create observations. Sparse points do not establish a plateau; lower auxiliary loss or different commands do not establish robustness. The fixed2000 endpoint is not selected using rollout scores.',
              'Unique episodes/windows are counted from actual committed-update records; windows within an episode are not independent demonstrations. Dataset task indices and LIBERO benchmark task IDs have different ordering.', '',
              'Control outcome entry: closedloop_report.md. Historical v3 results and unused heldout cases remain unchanged.']
    (BASE / 'learning_progress.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(H17=n, state=status[NAMES[2]]['state'], figures=str(figures), suffix=suffix)))


if __name__ == '__main__':
    main()
