"""Actual training and fixed validation measurements; no metric imputation."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent; EXP = BASE.parent; ROOT = EXP.parents[1]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = [('Augmentation only', ROOT / 'alignment/v8/outputs/full_data2000_attempt0/augmentation_only/seed0'),
              ('Video-memory consistency', ROOT / 'alignment/v8/outputs/full_data2000_attempt0/memory_consistency/seed0'),
              ('Action visual-readout consistency', EXP / 'outputs/full_data2000_attempt0/action_readout_consistency/seed0')]
    points, updates, sources, states = [], [], {}, {}
    for label, folder in models:
        statefile = folder / 'status.json'
        states[label] = json.loads(statefile.read_text()) if statefile.exists() else {'status': 'not_run', 'updates_completed': 0}
        for step in [0, 1000, 2000]:
            source = folder / f'validation_{step:05d}.json'
            if not source.exists(): continue
            value = json.loads(source.read_text())
            points.append(dict(model=label, step=step, clean_action_loss=value['mean_action_loss'],
                augmented_action_loss=value['mean_augmented_action_loss'], auxiliary_loss=value['mean_alignment_loss'],
                auxiliary_kind='action readout relative MSE' if label == models[2][0] else 'video memory relative MSE', source=str(source)))
            sources[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
        source = folder / 'updates.jsonl'
        if source.exists():
            raw = source.read_text().splitlines(); measured = [json.loads(s) for s in raw]
            assert [r['step'] for r in measured] == list(range(1, len(measured) + 1))
            for r in measured:
                updates.append(dict(model=label, step=r['step'], action_loss=r['action_loss'], clean_action_loss=r['clean_action_loss'],
                    augmented_action_loss=r['augmented_action_loss'], video_loss=r['video_loss'], auxiliary_loss=r['alignment_loss'], source=str(source)))
            sources[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    count = sum(r['model'] == models[2][0] for r in updates)
    finished = states[models[2][0]]['status'] == 'completed'
    suffix = 'completed2000' if finished else f'partial{count:04d}'
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    shared = Path(config['assets_root']) / 'analysis_exports/alignment/v12/evaluation/figures'
    shared.mkdir(parents=True, exist_ok=True)
    alias = BASE / 'figures'
    if not alias.exists(): alias.symlink_to(shared, target_is_directory=True)
    assert alias.resolve() == shared
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    colors = ['#888888', '#258a65', '#a65d22']
    for label, color in zip([m[0] for m in models], colors):
        selected = sorted([r for r in points if r['model'] == label], key=lambda r: r['step'])
        for ax, key in zip(axes[0, :2], ['clean_action_loss', 'augmented_action_loss']):
            if selected: ax.plot([r['step'] for r in selected], [r[key] for r in selected], 'o-', color=color, label=label)
    selected = sorted([r for r in points if r['model'] == models[2][0]], key=lambda r: r['step'])
    if selected: axes[0, 2].plot([r['step'] for r in selected], [r['auxiliary_loss'] for r in selected], 'o-', color=colors[2])
    else: axes[0, 2].text(.3, .5, 'not measured', transform=axes[0, 2].transAxes)
    titles = ['Clean action validation', 'Augmented action validation', 'Action-readout auxiliary validation']
    for ax, title in zip(axes[0], titles): ax.set_title(title)
    for ax, key, title in zip(axes[1], ['action_loss', 'video_loss', 'auxiliary_loss'], ['New arm: training action FM', 'New arm: training video FM', 'New arm: training readout consistency']):
        raw = [r for r in updates if r['model'] == models[2][0] and r[key] is not None]
        if raw:
            x = [r['step'] for r in raw]; y = [r[key] for r in raw]
            ax.plot(x, y, color=colors[2], alpha=.23, linewidth=.5, label='All raw measured updates')
            if len(y) >= 100:
                ax.plot(x[99:], np.convolve(y, np.ones(100) / 100, mode='valid'), color=colors[2], linewidth=1.5, label='Trailing100 recorded values')
        else: ax.text(.3, .5, 'not measured', transform=ax.transAxes)
        ax.set_title(title)
    for ax in axes.flat:
        ax.set_xlabel('Optimizer updates'); ax.set_ylabel('Loss'); ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=7); axes[1, 0].legend(fontsize=7)
    fig.suptitle(f'Action visual-readout consistency: {count}/2000 measured updates', fontsize=14)
    fig.text(.5, .012, 'Validation markers are real measurements. Different auxiliary representation spaces are not ranked. Video validation unavailable.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .95])
    for ext in ['png', 'pdf']: fig.savefig(shared / f'loss_{suffix}.{ext}', dpi=160)
    plt.close(fig)
    for stem, rows in [('validation_points', points), ('training_points', updates)]:
        if rows:
            with (BASE / f'{stem}_{suffix}.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    proof = dict(status='completed' if finished else 'partial_or_not_run', committed_new_updates=count,
        validation_points=points, source_sha256=sources, validation_video_loss=None,
        interpretation='Target/action-loss changes do not establish OOD improvement; fixed2000 endpoint remains unchanged.')
    (BASE / 'evidence').mkdir(exist_ok=True)
    (BASE / 'evidence/learning_progress.json').write_text(json.dumps(proof, indent=2) + '\n')
    lines = ['# Action visual-readout learning progress', '', f'Actual new updates:{count}/2000; state:{states[models[2][0]]["status"]}.', '',
             '|Model|Step|Clean FM|Augmented FM|Auxiliary|Space|', '|---|---:|---:|---:|---:|---|']
    for r in points: lines.append(f'|{r["model"]}|{r["step"]}|{r["clean_action_loss"]:.8f}|{r["augmented_action_loss"]:.8f}|{r["auxiliary_loss"]:.8f}|{r["auxiliary_kind"]}|')
    lines += ['', f'![Measured losses](figures/loss_{suffix}.png)', '',
        'All validation points and raw training records are retained in CSV. Lines add no measurements. Missing video updates are omitted, never zero-filled. Auxiliary values have different representation spaces; they are not a cross-method ranking. No result here proves improved closed-loop robustness.']
    (BASE / 'learning_progress.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(actual_new_updates=count, state=states[models[2][0]]['status'], figure=str(shared / f'loss_{suffix}.png'))), flush=True)


if __name__ == '__main__': main()
