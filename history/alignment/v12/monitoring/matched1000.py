"""CPU-only measured learning report for the cost-selected fixed1000 pair."""
import csv
import json
from pathlib import Path
import hashlib
import numpy as np

EXP = Path(__file__).resolve().parents[1]; ROOT = EXP.parents[1]; OUT = EXP / 'budget1000'


def main():
    plan = json.loads((OUT / 'evidence/control1000_plan.json').read_text())
    assert plan['matched_training_steps'] == 1000 and not plan['original_parent2000_completed']
    records, points, hashes = [], [], {}
    labels = [('memory_consistency', 'Video-memory consistency'), ('action_readout_consistency', 'Action visual-readout consistency')]
    for mode, label in labels:
        model = next(m for m in plan['models'] if m['mode'] == mode); folder = Path(model['checkpoint']).parent
        for step in [0, 1000]:
            source = folder / f'validation_{step:05d}.json'; value = json.loads(source.read_text())
            points.append(dict(model=label, step=step, clean_FM=value['mean_action_loss'], augmented_FM=value['mean_augmented_action_loss'],
                auxiliary=value['mean_alignment_loss'], auxiliary_space='video memory' if mode == 'memory_consistency' else 'action visual readout', source=str(source)))
            hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
        source = folder / 'updates.jsonl'; raw = source.read_text(); raw = raw[:raw.rfind('\n') + 1]
        updates = [json.loads(s) for s in raw.splitlines()][:1000]
        assert [r['step'] for r in updates] == list(range(1, 1001))
        for row in updates:
            records.append(dict(model=label, step=row['step'], sample=row['sample'], action_loss=row['action_loss'],
                video_loss=row['video_loss'], auxiliary_loss=row['alignment_loss']))
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    shared = Path(config['assets_root']) / 'analysis_exports/alignment/v12/budget1000/figures'; shared.mkdir(parents=True, exist_ok=True)
    alias = OUT / 'figures'
    if not alias.exists(): alias.symlink_to(shared, target_is_directory=True)
    assert alias.resolve() == shared
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#258a65', '#b16b32']; fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for (mode, label), color in zip(labels, colors):
        group = [r for r in points if r['model'] == label]
        for ax, key in zip(axes[0], ['clean_FM', 'augmented_FM']):
            ax.plot([r['step'] for r in group], [r[key] for r in group], 'o-', color=color, label=label)
    for ax, (mode, label), color in zip(axes[1], labels, colors):
        group = [r for r in points if r['model'] == label]
        ax.plot([r['step'] for r in group], [r['auxiliary'] for r in group], 'o-', color=color)
        ax.set_title(label + ': own auxiliary space')
    axes[0, 0].set_title('Clean validation action FM'); axes[0, 1].set_title('Augmented validation action FM')
    for ax in axes.flat:
        ax.set_xlabel('Optimizer updates'); ax.set_ylabel('Loss'); ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)
        ax.set_xticks([0, 1000])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Fixed1000 budget pilot: measured validation points only', fontsize=14)
    fig.text(.5, .01, 'Same20 held-out windows /10episodes. Auxiliary spaces differ and cannot be ranked. Original2000 plan not completed.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .95])
    for ext in ['png', 'pdf']: fig.savefig(shared / f'validation_matched1000.{ext}', dpi=170)
    plt.close(fig)
    for name, values in [('validation_matched1000.csv', points), ('training_prefix1000.csv', records)]:
        with (OUT / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    control = next(r for r in points if r['model'] == labels[0][1] and r['step'] == 1000)
    method = next(r for r in points if r['model'] == labels[1][1] and r['step'] == 1000)
    delta = {key: (method[key] / control[key] - 1) * 100 for key in ['clean_FM', 'augmented_FM']}
    proof = dict(status='completed_CPU_fixed1000_learning_readout', validation_points=points, relative_action_FM_change_percent=delta,
        selected_training_updates=1000, episodes=308, windows=999, validation_windows=20, validation_episodes=10,
        original2000_complete=False, new_closedloop_success_rate=None, source_sha256=hashes,
        plotting_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / 'evidence/learning_fixed1000.json').write_text(json.dumps(proof, indent=2) + '\n')
    lines = ['# v12 fixed1000: measured learning progress', '',
        'Original2000 training was stopped for measured cost at the preselected durable1000 checkpoint. Both methods use1000 updates,308 training episodes and999 windows. The30-case list was the pre-GPU fallback; no validation number or new rollout selected it.', '',
        '|Method|Step|Clean FM|Augmented FM|Own auxiliary|Space|', '|---|---:|---:|---:|---:|---|']
    for r in points: lines.append(f'|{r["model"]}|{r["step"]}|{r["clean_FM"]:.8f}|{r["augmented_FM"]:.8f}|{r["auxiliary"]:.8f}|{r["auxiliary_space"]}|')
    lines += ['', f'Against the matched memory control: clean FM{delta["clean_FM"]:+.2f}%, augmented FM{delta["augmented_FM"]:+.2f}%. Clean FM remains above the common C0 starting value. These measurements do not establish closed-loop robustness or convergence.', '',
        '![Actual validation curves](figures/validation_matched1000.png)', '',
        'The moving clean-student targets and gradient routes differ between spaces. Equal coefficient0.1 does not imply equal gradient strength. Per-step raw training prefixes and all four measured validation points are retained in CSV; video validation unavailable. Primary closed-loop results belong to this budget1000 directory and remain unavailable until actual trials complete.']
    (OUT / 'learning_progress.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status=proof['status'], delta_percent=delta, figure=str(shared / 'validation_matched1000.png'))), flush=True)


if __name__ == '__main__': main()
