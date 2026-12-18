"""Read completed P50k/DINO20k evidence without policy updates or new targets."""
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_completed_review_20261116_v3')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def paired(left, right):
    a = {r['sample']: r for r in left['samples']}
    b = {r['sample']: r for r in right['samples']}
    assert a.keys() == b.keys() and len(a) == 142
    episodes = {}
    for key in sorted(a):
        assert a[key]['task_index'] == b[key]['task_index']
        episodes.setdefault(key.split(':')[0], []).append(
            (a[key]['action_loss'], b[key]['action_loss']))
    records = [dict(episode=ep, control=statistics.mean(r[0] for r in rows),
                    aligned=statistics.mean(r[1] for r in rows)) for ep, rows in sorted(episodes.items())]
    assert len(records) == 71
    return dict(episodes_lower=sum(r['aligned'] < r['control'] for r in records),
                episodes_higher=sum(r['aligned'] > r['control'] for r in records),
                all_episode_pairs=records)


def main():
    plan = read(BASE / 'plan.json')
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    ids = set()
    for path in plan['proofs']:
        proof = read(ROOT / path)
        assert proof['status'] == 'completed'
        ids.update([str(proof['training_job']), str(proof['CPU_job'])])
    raw = subprocess.check_output(['sacct', '-X', '-j', ','.join(sorted(ids)), '-n', '-P',
                                   '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
              for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(v['state'] == 'COMPLETED' and v['exit_code'] == '0:0' for v in states.values())
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/completed_review_20261116_v3'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output, target_is_directory=True)

    p_values = {}
    for arm in ['semantic_control', 'semantic_theia']:
        p_values[arm] = read(ROOT / f'alignment/v46/outputs/continuation50000_attempt0/{arm}/seed0/validation_50000.json')
        assert p_values[arm]['windows'] == 142 and p_values[arm]['episodes'] == 71
    p_result = paired(p_values['semantic_control'], p_values['semantic_theia'])
    control, aligned = [p_values[a]['mean_action_loss'] for a in ['semantic_control', 'semantic_theia']]
    p_result.update(control_FM=control, theia_FM=aligned, relative_difference_percent=100 * (aligned / control - 1))

    rows, validations = [], {}
    for end in [5000, 10000, 15000, 20000]:
        folder = ROOT / f'alignment/v51/outputs/dinov3_full{end}_attempt1/warm_theia/seed0'
        rows.extend(json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines())
        for path in sorted(folder.glob('validation_*.json')):
            step = int(path.stem.split('_')[-1])
            value = read(path)
            assert value['windows'] == 142 and value['episodes'] == 71
            if step in validations:
                assert value == validations[step]
            validations[step] = value
    assert [r['step'] for r in rows] == list(range(1, 20001))
    points = []
    for step, value in sorted(validations.items()):
        record = dict(step=step, action_FM=value['mean_action_loss'],
                      alignment_cosine_loss=value['mean_alignment_loss'],
                      correct_over_wrong_task_margin=value['mean_correct_over_wrong_task_margin'])
        for key in ['current_external', 'current_wrist', 'future_external', 'future_wrist', 'teacher_repeat_current_future_loss']:
            measured = [r[key] for r in value['samples'] if r[key] is not None]
            record[key] = statistics.mean(measured) if measured else None
            record[key + '_windows'] = len(measured)
        points.append(record)
    columns = ['step', 'sample', 'episode_index', 'task_index', 'action_loss', 'alignment_loss', 'video_loss']
    with (output / 'DINO_raw_train_20000.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows({k: r[k] for k in columns} for r in rows)
    with (output / 'DINO_validation_20000.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader(); writer.writerows(points)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for ax, field, title in zip(axes[0], ['action_loss', 'video_loss', 'alignment_loss'],
                               ['Action training / FM', 'Video training / FM', 'DINO training / cosine loss']):
        measured = [r for r in rows if r[field] is not None]
        xs, ys = [r['step'] for r in measured], [r[field] for r in measured]
        assert all(np.isfinite(ys)), field
        ax.plot(xs, ys, color='#2563eb', lw=.3, alpha=.16)
        if len(ys) >= 100:
            ax.plot(xs[99:], np.convolve(ys, np.ones(100)/100, mode='valid'), color='#2563eb', lw=1)
        ax.set(title=title, xlabel='Optimizer updates', ylabel='Loss')
    xs = [p['step'] for p in points]
    axes[1, 0].plot(xs, [p['action_FM'] for p in points], 'o-', color='#2563eb')
    axes[1, 0].set(title='Action validation / 142 windows', xlabel='Optimizer updates', ylabel='FM loss')
    for key, label in [('current_external', 'Current external'), ('current_wrist', 'Current wrist'),
                       ('future_external', 'Future external'), ('future_wrist', 'Future wrist')]:
        axes[1, 1].plot(xs, [p[key] for p in points], 'o-', ms=3, lw=1, label=label)
    axes[1, 1].plot(xs, [p['teacher_repeat_current_future_loss'] for p in points], '--', label='Repeat current teacher / future')
    axes[1, 1].legend(fontsize=6)
    axes[1, 1].set(title='Teacher readouts / cosine loss', xlabel='Optimizer updates', ylabel='Loss')
    axes[1, 2].plot(xs, [p['correct_over_wrong_task_margin'] for p in points], 'o-', color='#0f766e')
    axes[1, 2].set(title='Correct minus wrong-task advantage', xlabel='Optimizer updates', ylabel='Wrong loss minus correct loss')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Clean LIBERO-10 / DINOv3 dense patch / actual 20,000 updates\nRaw training points and every measured validation point; no OOD control claim')
    for ext in ['png', 'pdf']:
        fig.savefig(output / f'DINO_20000_curves.{ext}', dpi=150)
    plt.close(fig)
    first, middle, last = points[0], next(p for p in points if p['step'] == 5000), points[-1]
    d_result = dict(validation_points=points, raw_training_points=20000,
                    measured_training_points_per_loss={k: sum(r[k] is not None for r in rows) for k in ['action_loss', 'video_loss', 'alignment_loss']},
                    smooth_scope='100 consecutive measured values, not necessarily 100 optimizer updates; raw points retained; missing values never filled',
                    FM_0_to20000_percent=100 * (last['action_FM'] / first['action_FM'] - 1),
                    FM_5000_to20000_percent=100 * (last['action_FM'] / middle['action_FM'] - 1),
                    fitting_not_control_evidence=True)
    result = dict(status='completed_CPU_readonly_review', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
                  plan_sha256=plan['identity_sha256'], storage=storage, scheduler=states,
                  P50000=p_result, DINO20000=d_result, new_GPU_computation=0, new_rollouts=0,
                  video_validation='unavailable: not measured by frozen training runtime')
    write(output / 'summary.json', result)
    (BASE / 'findings.md').write_text(
        '# 已完成训练的补充核对\n\n'
        f'共享整个目录本次实测 {storage["used_bytes"]/1e9:.3f} GB / 400 GB，新增图表预留10 MB，旧文件全部保留。\n\n'
        f'动作可见P的50k匹配验证：无对齐 {control:.9f}，Theia {aligned:.9f}，相对 {p_result["relative_difference_percent"]:+.3f}%；'
        f'71验证episodes中较低{p_result["episodes_lower"]}、较高{p_result["episodes_higher"]}。这是拟合证据，不是控制收益。双方固定50k已完成；80条开发闭环仍在运行，20k OOD全零负结果保留。\n\n'
        f'DINO20k已独立恢复通过：动作验证FM {last["action_FM"]:.9f}，比5k {d_result["FM_5000_to20000_percent"]:+.3f}%；'
        f'对齐cosine loss {middle["alignment_cosine_loss"]:.6f} → {last["alignment_cosine_loss"]:.6f}。'
        '教师拟合继续改善，动作验证没有相应一致改善，固定20k已完成，140条开发闭环在执行恢复，不据此自动延长或声称OOD收益。\n\n'
        '[完整原始点和统计](results/summary.json) · [DINO20k曲线](results/DINO_20000_curves.png)。'
        '视频验证未测，保留unavailable；没有新训练、目标编码或rollout。\n')
    write(BASE / 'completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
                                      summary_sha256=sha(output / 'summary.json')))
    print(json.dumps(dict(status='completed', used_bytes=storage['used_bytes'], P50000=p_result['relative_difference_percent'], DINO20000_FM=last['action_FM'])))


if __name__ == '__main__':
    main()
