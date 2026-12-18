"""CPU plots of existing raw training and the seven fixed validation measurements."""
import csv
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v19.training_common import ROOT, HERE as BASE, MODES, load_plan, read, sha, digest

HERE = Path(__file__).resolve().parent


def csv_file(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = load_plan()
    manifest = read(HERE / 'source_manifest.json')
    assert digest({k: v for k, v in manifest.items() if k != 'identity_sha256'}) == manifest['identity_sha256']
    assert manifest['training_plan_sha256'] == plan['identity_sha256']
    for name, expected in manifest['sources'].items():
        assert sha(ROOT / name) == expected, name
    proof = read(BASE / f'full_{MODES[0]}_admission.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    destination = HERE / f'actual5000_CPU_{os.environ["SLURM_JOB_ID"]}'
    destination.mkdir(exist_ok=False)
    settings = [('Memory', ROOT / 'alignment/v16/outputs/native5000_attempt0/native_official_memory/seed0'),
                ('Theia 1.74', ROOT / 'alignment/v18/outputs/theia5000_attempt0/native_memory_theia_current/seed0'),
                ('Theia 0.174', BASE / 'outputs/theia5000_attempt0/native_memory_theia_current/seed0')]
    validation, training, bins, coverage = [], [], [], []
    raw_fields = ['clean_action_loss', 'augmented_action_loss', 'video_loss', 'alignment_loss', 'semantic_loss', 'grad_norm', 'semantic_weight']
    metrics = ['mean_action_loss', 'mean_official_optical_action_loss', 'mean_background_action_loss', 'mean_video_loss', 'mean_alignment_loss', 'mean_semantic_loss']
    reference_samples = None
    for label, directory in settings:
        updates = [json.loads(line) for line in (directory / 'updates.jsonl').read_text().splitlines()]
        assert len(updates) == 5000 and [r['step'] for r in updates] == list(range(1, 5001))
        assert [r['sample'] for r in updates] == plan['training_sequence']
        for row in updates:
            training.append(dict(setting=label, step=row['step'], sample=row['sample'], episode_index=row['episode_index'], **{field: row.get(field) for field in raw_fields}))
        coverage.append(dict(setting=label, optimizer_updates=5000, episodes=len({r['episode_index'] for r in updates}), windows=len({r['sample'] for r in updates}), clipped_norm_above1=sum(r['grad_norm'] > 1 for r in updates)))
        for start in range(0, 5000, 100):
            part = updates[start:start + 100]
            row = dict(setting=label, step=part[-1]['step'], measurements=len(part))
            for field in raw_fields:
                observed = [r[field] for r in part if r.get(field) is not None]
                row[field] = float(np.mean(observed)) if observed else None
            bins.append(row)
        for step in plan['validation_steps']['full']:
            value = read(directory / f'validation_{step:05d}.json')
            keys = [r['sample'] for r in value['samples']]
            if reference_samples is None:
                reference_samples = keys
            assert keys == reference_samples and value['windows'] == 20 and value['episodes'] == 10
            validation.append(dict(setting=label, step=step, **{field: value.get(field) for field in metrics}))
    assert len(training) == 15000 and len(validation) == 21
    csv_file(destination / 'training_raw.csv', training)
    csv_file(destination / 'training_100_update_bins.csv', bins)
    csv_file(destination / 'validation_actual_points.csv', validation)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    storage = read(ROOT / 'alignment/v6/storage.json')
    figures = Path(storage['assets_root']) / f'figures/v19_weight_tenth/learning_CPU_{os.environ["SLURM_JOB_ID"]}'
    figures.mkdir(parents=True, exist_ok=False)
    colors = ['#df9c39', '#ae6aa5', '#4b8d9a']
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    titles = ['Clean action FM', 'Official optical action FM', 'Background action FM', 'Video FM', 'Memory relative MSE', 'Theia loss (unweighted)']
    for axis, field, title in zip(axes.flat, metrics, titles):
        for (label, _), color in zip(settings, colors):
            points = [r for r in validation if r['setting'] == label and r[field] is not None]
            if points:
                axis.plot([r['step'] for r in points], [r[field] for r in points], 'o-', label=label, color=color, markersize=4)
        axis.set_title(title)
        axis.set_xlabel('Optimizer updates')
        axis.grid(alpha=.15)
    axes.flat[0].legend(frameon=False)
    fig.suptitle('Fixed20 validation windows /10 episodes; actual seven measurements, no interpolation')
    fig.tight_layout()
    for extension in ['png', 'pdf']:
        fig.savefig(figures / f'validation_losses.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, field, title in zip(axes.flat, ['clean_action_loss', 'video_loss', 'semantic_loss', 'grad_norm'], ['Clean action FM', 'Video FM', 'Theia loss (unweighted)', 'Global norm before clipping']):
        for (label, _), color in zip(settings, colors):
            raw = [r for r in training if r['setting'] == label and r[field] is not None]
            mean = [r for r in bins if r['setting'] == label and r[field] is not None]
            axis.scatter([r['step'] for r in raw], [r[field] for r in raw], color=color, s=2, alpha=.04, rasterized=True)
            axis.plot([r['step'] for r in mean], [r[field] for r in mean], color=color, label=label)
        if field == 'grad_norm':
            axis.axhline(1, color='black', linestyle=':', linewidth=1)
        axis.set_title(title)
        axis.set_xlabel('Optimizer updates')
        axis.grid(alpha=.15)
    axes.flat[0].legend(frameon=False)
    fig.suptitle('All raw training points +100-update means; 5,000 new /10,000 reused updates')
    fig.tight_layout()
    for extension in ['png', 'pdf']:
        fig.savefig(figures / f'training_losses.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    result = dict(status='completed_CPU_actual5000_curves', CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  plan_sha256=plan['identity_sha256'], analysis_source_sha256=manifest['identity_sha256'], raw_training_rows=15000, new_optimizer_updates=5000, reused_updates=10000,
                  fixed_validation_steps=plan['validation_steps']['full'], validation_windows=20, independent_episodes=10,
                  coverage=coverage, figures=str(figures), AI_image_review='pending actual inspection', human_reviews=0,
                  missing_fields='Theia losses unavailable for Memory without Theia, omitted rather than plotted as zero',
                  limits='Loss curves alone do not establish control gains or convergence. Lines connect measured points; raw values retained. No new validation computation, GPU, teacher generation or rollout.')
    (destination / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
