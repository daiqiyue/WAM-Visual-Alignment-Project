"""CPU-only actual log curves; teacher cosine and self-memory MSE stay separate."""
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
NAMES = ['Augmentation only', 'Self-consistency', 'Clean Theia target']
COLORS = ['#888888', '#377eb8', '#e67e22']


def collect():
    folders = [ROOT / 'alignment/v8/outputs/full_data2000_attempt0/augmentation_only/seed0',
               ROOT / 'alignment/v8/outputs/full_data2000_attempt0/memory_consistency/seed0',
               EXPERIMENT / 'outputs/full_data2000_attempt0/teacher_anchored/seed0']
    training = []; validation = []; statuses = {}; fixed = None; hashes = {}
    for name, folder in zip(NAMES, folders):
        path = folder / 'updates.jsonl'
        raw = path.read_bytes() if path.exists() else b''
        records = [json.loads(line) for line in raw.splitlines(keepends=True) if line.endswith(b'\n')]
        if path.exists(): hashes[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        assert [r['step'] for r in records] == list(range(1, len(records) + 1))
        state = json.loads((folder / 'status.json').read_text()) if (folder / 'status.json').exists() else {}
        statuses[name] = dict(state=state.get('status', 'not_run'), committed_updates=len(records),
                              episodes=len({r['episode_index'] for r in records}),
                              windows=len({r['sample'] for r in records}),
                              video_updates=sum(r['video_loss'] is not None for r in records))
        if state.get('status') == 'completed': assert len(records) == state['updates_completed'] == 2000
        for r in records:
            training.append(dict(model=name, step=r['step'], sample=r['sample'],
                episode_index=r['episode_index'], task_index=r['task_index'],
                action_loss=r['action_loss'], clean_action_loss=r['clean_action_loss'],
                augmented_action_loss=r['augmented_action_loss'], video_loss=r['video_loss'],
                auxiliary_loss=r['alignment_loss'], auxiliary_kind='Theia 1-cosine' if name == NAMES[2] else 'memory MSE',
                source=str(path)))
        for path in sorted(folder.glob('validation_*.json')):
            match = re.fullmatch(r'validation_(\d+)\.json', path.name)
            if not match: continue
            raw = path.read_bytes(); metric = json.loads(raw); step = int(match[1])
            assert step in [0, 1000, 2000]
            keys = [r['sample'] for r in metric['samples']]
            if fixed is None: fixed = keys
            assert fixed == keys and metric['windows'] == 20 and metric['episodes'] == 10
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
            validation.append(dict(model=name, step=step, action_loss=metric['mean_action_loss'],
                augmented_action_loss=metric['mean_augmented_action_loss'],
                auxiliary_loss=metric['mean_alignment_loss'], clean_alignment_loss=metric.get('mean_clean_alignment_loss'),
                auxiliary_kind='Theia 1-cosine' if name == NAMES[2] else 'memory MSE', source=str(path)))
    if statuses[NAMES[2]]['committed_updates']:
        old = [r for r in training if r['model'] == NAMES[0]]
        new = [r for r in training if r['model'] == NAMES[2]]
        assert all((a['sample'], a['task_index'], a['episode_index']) ==
                   (b['sample'], b['task_index'], b['episode_index']) for a, b in zip(old, new))
    return training, validation, statuses, hashes


def figures_dir():
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    target = Path(config['assets_root']) / 'analysis_exports/alignment/v11/evaluation/figures'
    target.mkdir(parents=True, exist_ok=True)
    local = BASE / 'figures'
    if local.is_symlink(): assert local.resolve() == target
    else:
        assert not local.exists(); local.symlink_to(target, target_is_directory=True)
    return local


def csv_write(path, records):
    assert records
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)


def main():
    train, val, states, hashes = collect(); figures = figures_dir()
    n = states[NAMES[2]]['committed_updates']
    suffix = 'completed2000' if states[NAMES[2]]['state'] == 'completed' else f'partial{n:04d}'
    csv_write(BASE / f'training_points_{suffix}.csv', train)
    csv_write(BASE / f'validation_points_{suffix}.csv', val)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    specs = [('action_loss', 'Clean action FM'), ('augmented_action_loss', 'Augmented action FM'),
             ('auxiliary_loss', 'Frozen clean Theia target (1 - cosine)'),
             ('auxiliary_loss', 'Clean-student memory target (MSE)')]
    for i, (ax, (key, title)) in enumerate(zip(axes.flat, specs)):
        for name, color in zip(NAMES, COLORS):
            if i == 2 and name != NAMES[2] or i == 3 and name == NAMES[2]: continue
            selected = [r for r in val if r['model'] == name]
            if selected: ax.plot([r['step'] for r in selected], [r[key] for r in selected], 'o-', color=color, label=name)
            if i == 2 and selected:
                ax.plot([r['step'] for r in selected], [r['clean_alignment_loss'] for r in selected],
                        's--', color=color, alpha=.65, label='Clean-student readout')
        ax.set(title=title, xlabel='Optimizer updates', ylabel='Validation loss', xlim=(-50, 2050))
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle(f'Seed 0, fixed 20 windows / 10 episodes | new arm {n}/2000\nOnly markers are measurements; auxiliary metrics have different target spaces', fontsize=11)
    for ext in ['png', 'pdf']: fig.savefig(figures / f'validation_{suffix}.{ext}', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for i, (ax, (key, title)) in enumerate(zip(axes.flat, [
        ('action_loss', 'Mean clean / augmented action FM'), ('video_loss', 'Clean video FM'),
        ('auxiliary_loss', 'Frozen clean Theia target (1 - cosine)'), ('auxiliary_loss', 'Clean-student memory MSE')])):
        for name, color in zip(NAMES, COLORS):
            if i == 2 and name != NAMES[2] or i == 3 and name == NAMES[2]: continue
            all_rows = [r for r in train if r['model'] == name]
            selected = [r for r in all_rows if r[key] is not None]
            if not selected: continue
            ax.scatter([r['step'] for r in selected], [r[key] for r in selected], s=3, alpha=.12, color=color)
            means = []
            for end in range(100, len(all_rows) + 1, 100):
                block = [r[key] for r in all_rows[end-100:end] if r[key] is not None]
                if block: means.append((end, float(np.mean(block))))
            ax.plot([r[0] for r in means], [r[1] for r in means], color=color, label=name)
        ax.set(title=title, xlabel='Optimizer updates', ylabel='Training loss'); ax.grid(alpha=.2)
        if ax.has_data(): ax.legend(fontsize=8)
    fig.suptitle('All raw updates retained; lines are 100-update block means. Missing video targets omitted.', fontsize=11)
    for ext in ['png', 'pdf']: fig.savefig(figures / f'training_{suffix}.{ext}', dpi=170)
    plt.close(fig)
    proof = dict(status='actual_log_measurements_only', states=states, validation_points=val,
        video_validation='unavailable', source_sha256=hashes, figure_suffix=suffix,
        scope='same augmented action objective; teacher cosine and memory MSE are not directly comparable')
    (BASE / 'evidence/learning_progress.json').write_text(json.dumps(proof, indent=2) + '\n')
    lines = ['# Clean-teacher / augmented-student learning progress', '',
        f'New arm: {n}/2000 committed updates. Fixed 20 episode-disjoint validation windows / 10 episodes.', '',
        '|Model|Step|Clean action FM|Augmented action FM|Auxiliary|Metric|', '|---|---:|---:|---:|---:|---|']
    for r in val: lines.append(f"|{r['model']}|{r['step']}|{r['action_loss']:.8f}|{r['augmented_action_loss']:.8f}|{r['auxiliary_loss']:.8f}|{r['auxiliary_kind']}|")
    lines += ['', f'![Validation](figures/validation_{suffix}.png)', f'![Training](figures/training_{suffix}.png)', '',
        'Markers are actual measurements; connecting lines do not add measurements. No video-validation loss was recorded. Auxiliary metrics use different teachers/target spaces and must not be ranked against each other.',
        'Independent original C0 initialization; C0 previously saw libero_all, posttraining only LIBERO-10. The exact v8 augmentation, action/video objectives, sampler and fixed2000 endpoint are retained. No checkpoint is selected from development rollout outcomes.',
        'Lower representation or action losses alone do not demonstrate improved OOD control; see the paired closed-loop report.']
    (BASE / 'learning_progress.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(updates=n, state=states[NAMES[2]]['state'], figures=str(figures))))


if __name__ == '__main__': main()
