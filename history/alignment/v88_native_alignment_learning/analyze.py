"""Read existing clean validation and captures; no model, fit, GPU or rollout."""
import csv
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def csv_write(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = json.loads((BASE / 'plan.json').read_text())
    assert not os.environ.get('CUDA_VISIBLE_DEVICES'), 'CPU-only job required'
    for path, expected in p['sources'].items():
        assert sha(path) == expected, path
    out = Path(p['output'])
    assert not out.exists(), 'Never overwrite or automatically retry a completed analysis'
    used = int(subprocess.check_output(['du', '-s', '-B1', p['shared_root']], text=True).split()[0])
    assert used + p['reserved_new_bytes'] < p['cap_bytes']
    out.mkdir(parents=True)
    write(out / 'capacity.json', dict(used_bytes=used, reserved_new_bytes=p['reserved_new_bytes'], cap_bytes=p['cap_bytes']))
    write(out / 'plan.json', p)
    observations = []
    sample_sets = {}
    teacher_refs = {}
    for source in p['validation']:
        v = json.loads(Path(source['path']).read_text())
        arm, step = source['arm'], source['step']
        assert v['windows'] == 142 and v['episodes'] == 71
        samples = tuple(x['sample'] for x in v['samples'])
        if sample_sets:
            assert samples == next(iter(sample_sets.values()))
        sample_sets[arm, step] = samples
        for item in v['samples']:
            episode = int(item['sample'].split(':')[0].removeprefix('episode'))
            readers = item['common_true_time_teacher_metrics_by_reader']
            assert len(readers) == 8
            for reader, metrics in enumerate(readers):
                for time in ['current', 'near_future']:
                    if metrics[time] is None:
                        continue
                    for camera in ['external', 'wrist']:
                        m = metrics[time][camera]
                        if not m:
                            continue
                        row = dict(arm=arm, step=step, sample=item['sample'], episode=episode,
                                   reader=reader, time=time, camera=camera)
                        row.update(m)
                        if time == 'near_future':
                            # These targets must be identical across arms/readers/steps.
                            key = item['sample'], camera
                            target = m['repeat_current_teacher_MSE'], m['repeat_current_teacher_cosine']
                            if key in teacher_refs:
                                assert target == teacher_refs[key]
                            teacher_refs[key] = target
                        observations.append(row)
    # The immutable source files already contain every reader-level raw point.
    # Avoid duplicating those large records; retain source hashes and episode rows.
    # Average readers and windows within episodes, then average the independent episodes.
    episode_groups = defaultdict(list)
    for r in observations:
        episode_groups[r['arm'], r['step'], r['time'], r['camera'], r['episode']].append(r)
    episode_rows = []
    fields = ['MSE', 'cosine', 'repeat_current_teacher_MSE', 'repeat_current_teacher_cosine',
              'repeat_predicted_current_MSE', 'zero_delta_MSE', 'predicted_delta_MSE']
    for key, values in sorted(episode_groups.items()):
        row = dict(zip(['arm', 'step', 'time', 'camera', 'episode'], key))
        for metric in fields:
            vals = [r[metric] for r in values if metric in r]
            row[metric] = float(np.mean(vals)) if vals else None
        row['windows'] = len({r['sample'] for r in values})
        episode_rows.append(row)
    csv_write(out / 'episode_metrics.csv', episode_rows)
    grouped = defaultdict(list)
    for r in episode_rows:
        grouped[r['arm'], r['step'], r['time'], r['camera']].append(r)
    curves = []
    for key, values in sorted(grouped.items()):
        row = dict(zip(['arm', 'step', 'time', 'camera'], key))
        row['episodes'] = len(values)
        for metric in fields:
            vals = [r[metric] for r in values if r[metric] is not None]
            row[metric] = float(np.mean(vals)) if vals else None
        curves.append(row)
    for r in curves:
        origin = next(x for x in curves if x['arm'] == r['arm'] and x['step'] == 0 and
                      x['time'] == r['time'] and x['camera'] == r['camera'])
        r['MSE_change_from_C0_percent'] = 100 * (r['MSE'] / origin['MSE'] - 1)
        if r['time'] == 'near_future':
            r['predicted_delta_to_zero_delta_MSE_ratio'] = r['predicted_delta_MSE'] / r['zero_delta_MSE']
    csv_write(out / 'learning_curves.csv', [
        {k: r.get(k, '') for k in sorted(set().union(*(r.keys() for r in curves)))} for r in curves])
    # Only C0 captures exist: do not extend this noise result to trained models.
    arrays = np.load(p['capture'], allow_pickle=False)
    prediction = arrays['native_BF16_predictions'].astype(np.float64)
    targets = arrays['teacher_targets'].astype(np.float64)
    windows = arrays['window_for_observation']
    noise_rows = []
    for window in range(4):
        ps = prediction[windows == window]
        assert ps.shape == (4, 2, 2, 64, 1024)
        for t, time in enumerate(['current', 'near_future']):
            for c, camera in enumerate(['external', 'wrist']):
                a, y = ps[:, t, c], targets[window, t, c]
                average = a.mean(0)
                mse = np.mean((a - y) ** 2)
                bias = np.mean((average - y) ** 2)
                variance = np.mean((a - average) ** 2)
                assert abs(mse - bias - variance) < 1e-12
                dynamics = np.mean((targets[window, 1, c] - targets[window, 0, c]) ** 2)
                noise_rows.append(dict(window=window, time=time, camera=camera,
                    single_prediction_MSE=float(mse), mean_four_predictions_MSE=float(bias),
                    noise_variance=float(variance), noise_fraction_of_MSE=float(variance / mse),
                    teacher_current_future_MSE=float(dynamics),
                    noise_variance_to_teacher_dynamics=float(variance / dynamics)))
    csv_write(out / 'C0_noise_decomposition.csv', noise_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    colors = dict(none='#777777', current='#2878b5', future='#c85827')
    for t, time in enumerate(['current', 'near_future']):
        for c, camera in enumerate(['external', 'wrist']):
            ax = axes[t, c]
            for arm in ['none', 'current', 'future']:
                rows = sorted([r for r in curves if r['time'] == time and r['camera'] == camera and r['arm'] == arm], key=lambda r:r['step'])
                ax.plot([r['step'] for r in rows], [r['MSE_change_from_C0_percent'] for r in rows], '.-', label=arm, color=colors[arm])
            ax.axhline(0, color='black', linewidth=.5)
            ax.set_title(f'{time.replace("_", " ")} / {camera}')
            ax.set_ylabel('Readout MSE change from C0 (%)')
            ax.grid(alpha=.2)
            if t == 1:
                ax.set_xlabel('Action updates (existing checkpoints)')
    axes[0,0].legend(frameon=False)
    fig.suptitle('Native 784-token policies: held-out clean teacher readout\n71 episodes; existing measurements only; no control-success inference', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'readout_progress.png', dpi=170)
    fig.savefig(out / 'readout_progress.pdf')
    plt.close(fig)
    endpoints = [r for r in curves if r['step'] in [0,7500,10000]]
    result = dict(status='completed_CPU_existing_data_only', job=os.environ.get('SLURM_JOB_ID'),
                  output=str(out), windows=142, episodes=71, validation_sources=len(p['validation']),
                  curve_points=len(curves), observations=len(observations), endpoints=endpoints,
                  C0_noise_decomposition=noise_rows, GPU_hours=0, new_training_updates=0, new_rollouts=0,
                  limits=['Eight readers and two windows are repeated episode measurements.',
                          'C0 noise decomposition is only four clean training windows, four seeds each.',
                          'Readout metrics and noise variance do not establish OOD or control benefit.',
                          'No averaging or readout change is applied to any deployed policy.'])
    write(out / 'completed.json', result)
    write(BASE / 'completed.json', dict(status=result['status'], result=str(out/'completed.json'), sha256=sha(out/'completed.json')))
    print(json.dumps({k:result[k] for k in ['status','output','curve_points','observations','new_training_updates','new_rollouts']}), flush=True)


if __name__ == '__main__':
    main()
