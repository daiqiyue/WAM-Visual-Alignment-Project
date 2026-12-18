"""All measured first5k points; no new targets, GPU computation or policy trials."""
import csv
import json
import os
from pathlib import Path
import statistics
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_dinov3_learning5000')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = Path(__file__).resolve().parent


def main():
    plan = json.loads((BASE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    proof = json.loads((ROOT / 'alignment/v51/main_endpoint_5000_verified.json').read_text())
    assert proof['status'] == 'completed' and proof['target'] == 5000
    folder = ROOT / 'alignment/v51/outputs/dinov3_full5000_attempt1/warm_theia/seed0'
    assert (folder / 'step_05000_locked.pt').resolve() == Path(proof['checkpoint']).resolve()
    rows = [json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == list(range(1, 5001))
    points, readouts = [], []
    for original in proof['points']:
        step = original['step']
        value = json.loads((folder / f'validation_{step:05d}.json').read_text())
        assert value['windows'] == 142 and value['episodes'] == 71
        for key in ['mean_action_loss', 'mean_alignment_loss', 'mean_correct_over_wrong_task_margin']:
            assert value[key] == original[key]
        points.append(dict(step=step, action_FM=value['mean_action_loss'],
                           alignment_cosine_loss=value['mean_alignment_loss'],
                           correct_over_wrong_task_margin=value['mean_correct_over_wrong_task_margin']))
        split = dict(step=step)
        for key in ['current_external', 'current_wrist', 'future_external', 'future_wrist',
                    'teacher_repeat_current_future_loss']:
            measured = [r[key] for r in value['samples'] if r[key] is not None]
            split[key] = statistics.mean(measured) if measured else None
            split[key + '_windows'] = len(measured)
        readouts.append(split)
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(5_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v51_DINO_dense_patch/learning5000_v1'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output, target_is_directory=True)
    fields = ['step', 'sample', 'episode_index', 'task_index', 'action_loss', 'video_loss', 'alignment_loss']
    with (output / 'raw_train.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in rows)
    for name, records in [('validation.csv', points), ('teacher_readouts.csv', readouts)]:
        with (output / name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    figure, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for axis, key, title in zip(axes[0], ['action_loss', 'video_loss', 'alignment_loss'],
                                ['Action training / FM', 'Video training / FM', 'DINOv3 training / cosine loss']):
        measured = [r for r in rows if r[key] is not None]
        xs = [r['step'] for r in measured]
        ys = [r[key] for r in measured]
        axis.plot(xs, ys, color='#2563eb', lw=.35, alpha=.16)
        axis.plot(xs[99:], np.convolve(ys, np.ones(100) / 100, mode='valid'), color='#2563eb', lw=1)
        axis.set(title=title, xlabel='Optimizer updates', ylabel='Loss')
    axes[1, 0].plot([p['step'] for p in points], [p['action_FM'] for p in points], 'o-', color='#2563eb')
    axes[1, 0].set(title='Action validation /142 windows', xlabel='Optimizer updates', ylabel='FM loss')
    for key, label in [('current_external', 'Current external'), ('current_wrist', 'Current wrist'),
                       ('future_external', 'Future external'), ('future_wrist', 'Future wrist')]:
        axes[1, 1].plot([r['step'] for r in readouts], [r[key] for r in readouts], 'o-', lw=1, ms=3, label=label)
    axes[1, 1].plot([r['step'] for r in readouts], [r['teacher_repeat_current_future_loss'] for r in readouts],
                     '--', color='#64748b', label='Repeat current teacher / future')
    axes[1, 1].set(title='Teacher readouts / cosine loss', xlabel='Optimizer updates', ylabel='Loss')
    axes[1, 1].legend(fontsize=7)
    axes[1, 2].plot([p['step'] for p in points], [p['correct_over_wrong_task_margin'] for p in points], 'o-', color='#0f766e')
    axes[1, 2].axhline(0, lw=.7, color='#64748b')
    axes[1, 2].set(title='Correct vs fixed wrong-task margin', xlabel='Optimizer updates', ylabel='Wrong loss minus correct loss')
    for axis in axes.flat:
        axis.spines[['top', 'right']].set_visible(False)
    figure.suptitle('DINOv3 patch supervision · clean LIBERO-10 · actual first5k updates\nRaw train points +100-update guide; all fixed validation points; no OOD control claim')
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('curves.' + suffix), dpi=150)
    plt.close(figure)
    result = dict(status='completed_CPU_curves', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
                  plan_sha256=plan['identity_sha256'], actual_training_points=5000,
                  validation_points=points, teacher_readouts=readouts,
                  train_episodes=proof['train_episodes'], distinct_train_windows=proof['train_windows'],
                  validation_episodes=71, validation_windows=142,
                  allocated_GPU_seconds_first5k=proof['allocated_segment_GPU_seconds'],
                  teacher_cost_checkpoint_scope=proof['teacher_cost_checkpoint_scope'],
                  relative_action_FM_0_to5k_percent=100 * (points[-1]['action_FM'] / points[0]['action_FM'] - 1),
                  actual_storage=storage, new_GPU_compute=0, new_rollouts=0,
                  interpretation='Teacher fitting improves; action FM change is small and nonmonotonic, not OOD control evidence. Repeated-current teacher reference uses true current teacher, not an inference input.')
    write(output / 'summary.json', result)
    write(BASE / 'completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          summary_sha256=sha(output / 'summary.json')))
    print(json.dumps({k: result[k] for k in ['status', 'actual_training_points', 'relative_action_FM_0_to5k_percent']}))


if __name__ == '__main__':
    main()
