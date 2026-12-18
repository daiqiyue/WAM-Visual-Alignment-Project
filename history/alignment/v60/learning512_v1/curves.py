"""All three predeclared512 endpoints and raw points; no outcome selection."""
import csv
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v60_learning512')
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
    import subprocess
    jobs = json.loads((ROOT / 'alignment/v60/jobs.json').read_text())
    wanted = [jobs[f'{arm}_smallfit512{suffix}'] for arm in plan['arms'] for suffix in ['', '_verify']]
    raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', ','.join(map(str, wanted)), '--format=JobIDRaw,State,ExitCode'], text=True)
    states = {r[0]: r[1:] for line in raw.splitlines() if (r := line.split('|'))[0] in set(map(str, wanted))}
    assert len(states) == 6 and all(v[:2] == ['COMPLETED', '0:0'] for v in states.values()), states
    write(BASE / 'scheduler_verified.json', dict(utc=now(), jobs=states))
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(5_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v60_kinematic_attention/learning512_v1'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output, target_is_directory=True)
    figure, axes = plt.subplots(2, 4, figsize=(15, 7), layout='constrained')
    summary, inputs, initial = {}, {}, None
    for arm, color in zip(plan['arms'], ['#64748b', '#d97706', '#2563eb']):
        proof_path = ROOT / f'alignment/v60/{arm}_smallfit512_verified.json'
        proof = json.loads(proof_path.read_text())
        assert proof['status'] == 'completed' and proof['updates'] == 512
        assert proof['plan_sha256'] == plan['qualification_plan_sha256']
        inputs[str(proof_path.relative_to(ROOT))] = sha(proof_path)
        folder = ROOT / f'alignment/v60/outputs/{arm}_smallfit512_attempt0/warm_theia/seed0'
        path = folder / 'updates.jsonl'
        inputs[str(path.relative_to(ROOT))] = sha(path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(1, 513))
        points = {'train': [], 'validation': []}
        for split, prefix, count in [('train', 'train_probe', 4), ('validation', 'validation', 20)]:
            for step in plan['measurement_steps']:
                path = folder / f'{prefix}_{step:05d}.json'
                inputs[str(path.relative_to(ROOT))] = sha(path)
                value = json.loads(path.read_text())
                assert value['windows'] == count
                points[split].append(dict(step=step, **{k: v for k, v in value.items() if k != 'samples'}))
        actual_initial = {split: points[split][0] for split in points}
        if initial is None:
            initial = actual_initial
        else:
            assert initial == actual_initial, 'Initial fixed-readout or C0 differs across arms'
        columns = ['step', 'sample', 'action_loss', 'video_loss', 'alignment_loss', 'attention_loss']
        with (output / f'{arm}_raw_train.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader(); writer.writerows({k: r.get(k) for k in columns} for r in rows)
        write(output / f'{arm}_fixed_readouts.json', points)
        for axis, field in zip(axes[0], ['action_loss', 'video_loss', 'alignment_loss', 'attention_loss']):
            selected = [r for r in rows if r.get(field) is not None]
            if not selected:
                continue
            xs, ys = [r['step'] for r in selected], [r[field] for r in selected]
            axis.plot(xs, ys, color=color, alpha=.18, lw=.4)
            axis.plot(xs[31:], np.convolve(ys, np.ones(32) / 32, mode='valid'), color=color, label=arm, lw=1)
        for axis, field in zip(axes[1], ['mean_action_loss', 'mean_alignment_loss',
                                       'mean_geometric_attention_KL', 'mean_uniform_attention_KL']):
            for split, style in [('train', '--'), ('validation', '-')]:
                selected = points[split]
                axis.plot([r['step'] for r in selected], [r[field] for r in selected],
                          style + 'o', color=color, lw=1, ms=3)
        summary[arm] = dict(points=points, allocated_GPU_seconds=proof['allocated_GPU_seconds'],
                            checkpoint_sha256=proof['checkpoint_sha256'],
                            actual_logged_updates=512, train_distinct_windows=len({r['sample'] for r in rows}))
    for axis, title in zip(axes[0], ['Action train / FM', 'Video train / FM', 'Point train / cosine', 'Added target-specific KL']):
        axis.set(title=title, xlabel='Optimizer updates', ylabel='Loss')
    for axis, title in zip(axes[1], ['Action readout / FM', 'Point teacher readout', 'Geometric-target attention KL', 'Uniform-target attention KL']):
        axis.set(title=title, xlabel='Optimizer updates', ylabel='Loss')
    for axis in axes.flat:
        axis.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=7)
    figure.suptitle('Independent C0 · same four clean training windows ·20 held-out windows\nAll raw training points +32-measurement guide; dashed=train4, solid=validation20; no OOD-control claim')
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('curves.' + suffix), dpi=150)
    plt.close(figure)
    write(output / 'summary.json', dict(status='completed_CPU_allthree512_curves', utc=now(),
          CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
          actual_input_hashes=inputs, arms=summary, actual_storage=storage,
          added_raw_attention_losses_have_different_targets_not_cross_method_score=True,
          new_GPU_compute=0, new_rollouts=0, main_training_admitted=False))
    write(BASE / 'completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          summary_sha256=sha(output / 'summary.json')))
    print('Completed all3 fixed512 endpoints, all1536raw updates and all0/256/512 readouts; main training requires review.')


if __name__ == '__main__':
    main()
