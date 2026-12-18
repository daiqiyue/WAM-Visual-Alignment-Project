"""Plot measured v13 training/validation points; no checkpoint selection."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'alignment/v13'


def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = BASE / 'outputs/full1000_attempt0/action_readout_consistency/seed0'
    updates_path = directory / 'updates.jsonl'
    validation_path = directory / 'validation_curve.jsonl'
    updates = [json.loads(line) for line in updates_path.read_text().splitlines()]
    validation = [json.loads(line) for line in validation_path.read_text().splitlines()]
    status = json.loads((directory / 'status.json').read_text())
    assert status['status'] == 'completed' and len(updates) == 1000
    assert [row['step'] for row in validation] == [0, 500, 1000]
    storage = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    assets = Path(storage['assets_root']) / 'figures/v13_calibrated_training1000'
    assets.mkdir(parents=True, exist_ok=True)
    assert not any(assets.iterdir()), 'Preserve previously generated figures'
    colors = ['#2563eb', '#dc6b25']
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    steps = np.array([row['step'] for row in updates])
    def train_curve(ax, key, label, color):
        measured = [row for row in updates if row[key] is not None]
        measured_steps = np.array([row['step'] for row in measured])
        values = np.array([row[key] for row in measured])
        ax.plot(measured_steps, values, color=color, alpha=.13, linewidth=.7)
        ax.plot(measured_steps[99:], np.convolve(values, np.ones(100)/100, mode='valid'), color=color, label=label+' (100 measured-point mean)')
    train_curve(axes[0,0], 'clean_action_loss', 'Clean action FM', colors[0])
    train_curve(axes[0,0], 'augmented_action_loss', 'Augmented action FM', colors[1])
    axes[0,0].set(title='Training action loss', yscale='log', ylabel='FM MSE (log scale)')
    for key,label,color in [('mean_action_loss','Clean',colors[0]),('mean_augmented_action_loss','Augmented',colors[1])]:
        axes[0,1].plot([r['step'] for r in validation], [r[key] for r in validation], marker='o', color=color, label=label)
    axes[0,1].set(title='Fixed validation action loss', yscale='log', ylabel='FM MSE (log scale)')
    train_curve(axes[1,0], 'alignment_loss', 'Training readout', colors[0])
    axes[1,0].plot([r['step'] for r in validation], [r['mean_alignment_loss'] for r in validation], marker='o', color=colors[1], label='Validation (3 measured points)')
    axes[1,0].set(title='Unweighted readout consistency', ylabel='Relative MSE')
    train_curve(axes[1,1], 'video_loss', 'Clean video FM', colors[0])
    axes[1,1].set(title='Original clean-video loss (measured updates only)', yscale='log', ylabel='FM MSE (log scale)')
    for ax in axes.flat:
        ax.set_xlabel('Optimizer updates'); ax.grid(alpha=.2); ax.legend(fontsize=8)
        ax.spines[['top','right']].set_visible(False)
    figure.suptitle('Calibrated visual-readout consistency: independent C0, seed 0, 1,000 updates\nValidation: 20 fixed windows / 10 held-out episodes; control performance evaluated separately', fontsize=12)
    for suffix in ['png','pdf']:
        figure.savefig(assets / ('loss_curves.'+suffix), dpi=160)
    plt.close(figure)
    csv_path = BASE / 'monitoring/validation1000.csv'
    with csv_path.open('x', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(validation[0]));writer.writeheader();writer.writerows(validation)
    result = dict(status='completed_measured_training_plot', optimizer_updates=1000,
                  validation_steps=[0,500,1000], plot=str(assets/'loss_curves.png'), PDF=str(assets/'loss_curves.pdf'),
                  training_allocated_GPU_seconds=2116, smoke_allocated_GPU_seconds=527,
                  training_process_elapsed_seconds=status['elapsed_seconds'], validation=validation,
                  video_loss_measured_updates=sum(r['video_loss'] is not None for r in updates),
                  video_loss_unmeasured_updates=sum(r['video_loss'] is None for r in updates),
                  inference_repeat_exact=status['inference_test']['exact_repeat'], resume=status['resume_test'],
                  interpretation='Augmented-action validation improved while clean-action validation worsened. Auxiliary validation improved modestly; three points do not establish a plateau or control benefit.',
                  source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),updates_path,validation_path,directory/'status.json']})
    (BASE/'monitoring/training_completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','plot','training_allocated_GPU_seconds']}))


if __name__=='__main__':main()
