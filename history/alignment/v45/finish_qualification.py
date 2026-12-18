"""Observe actual qualification jobs, preserve failures, and stop for main-run review."""
import csv
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v45_learning')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT, SHARED, now, sha, write
from v34 import safe_storage
from .runtime import BASE, plan
from .train import location


def accounting(jobs):
    ids = {str(v) for k, v in jobs.items() if k not in ['controller', 'mask_CPU', 'preflight_CPU']}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    result = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
        for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(result) == ids, 'Incomplete observation is not permission to restart GPU work'
    return result


def analyze(jobs, states):
    safe_storage.BASE = BASE; safe_storage.storage_check(10_000_000)
    out = SHARED / 'assets/cosmos_visual_alignment/v45_motion_weighting/qualification_learning_v1'
    out.mkdir(parents=True, exist_ok=False); (BASE / 'qualification_learning').symlink_to(out, target_is_directory=True)
    results = {}; fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for arm, label, color in [('zero', 'Uniform Theia control', '#64748b'), ('motion', 'External motion weighting', '#2563eb')]:
        folder = location(arm, 'smallfit512')
        proof = json.loads((BASE / f'{arm}_smallfit512_verified.json').read_text()); assert proof['status'] == 'completed'
        rows = [json.loads(x) for x in (folder / 'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(1, 513))
        columns = ['step', 'sample', 'episode_index', 'task_index', 'action_loss', 'alignment_loss', 'uniform_alignment_loss', 'video_loss']
        with (out / f'{arm}_raw_train.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
            writer.writerows({k: r[k] for k in columns} for r in rows)
        points = []
        for step in [0, 256, 512]:
            point = {'step': step}
            for kind in ['train_probe', 'validation']:
                value = json.loads((folder / f'{kind}_{step:05d}.json').read_text())
                assert value['windows'] == (4 if kind == 'train_probe' else 20)
                point[kind] = {k: v for k, v in value.items() if k != 'samples'}
            points.append(point)
        for ax, field, title in zip(axes[0], ['action_loss', 'uniform_alignment_loss', 'alignment_loss'],
            ['Training action FM', 'Uniform teacher metric', 'Arm-specific training alignment']):
            ax.plot([r['step'] for r in rows], [r[field] for r in rows], color=color, alpha=.2, lw=.4)
            ax.plot([r['step'] for r in rows][19:], np.convolve([r[field] for r in rows], np.ones(20)/20, mode='valid'), color=color, lw=1, label=label)
            ax.set(title=title, xlabel='Qualification updates', ylabel='Loss')
        for ax, field, title in zip(axes[1, :2], ['mean_action_loss', 'mean_uniform_alignment_loss'],
            ['Held-out action FM / 20 windows', 'Held-out uniform Theia metric']):
            ax.plot([p['step'] for p in points], [p['validation'][field] for p in points], 'o-', color=color, ms=3, label=label)
            ax.set(title=title, xlabel='Qualification updates', ylabel='Loss')
        results[arm] = dict(points=points, restore_proof=proof, teacher_only_loss=True)
    axes[1, 2].axis('off'); axes[1, 2].text(.02, .95,
        'Independent released C0 / each arm\n4 fixed clean training windows\n20 held-out windows / 10 episodes\n512 updates are qualification only\nUniform teacher metric is comparable\nWeighted loss differs by arm\nRaw training points retained\nNo new control rollout\nNo automatic main-run admission', va='top', fontsize=9)
    for ax in axes.flat: ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=7); axes[1, 0].legend(fontsize=7)
    fig.suptitle('Clean-only motion-weighted Theia: actual qualification, not OOD results')
    for suffix in ['png', 'pdf']: fig.savefig(out / ('curves.' + suffix), dpi=150)
    plt.close(fig)
    pair = {arm: torch.load(location(arm, 'smoke16') / 'step_00016_locked.pt', map_location='cpu', weights_only=False)['parameters']
        for arm in ['zero', 'motion']}
    names = [name for name in pair['zero'] if 'lora_' in name and not name.startswith('action_model.')]
    assert len(names) == 224
    difference = sum(float((pair['motion'][n].float() - pair['zero'][n].float()).square().sum()) for n in names) ** .5
    assert difference > 0
    cost = sum(states[str(jobs[role])]['seconds'] for role in ['zero_smoke16', 'motion_smoke16', 'zero_smallfit512', 'motion_smallfit512'])
    write(out / 'summary.json', dict(status='completed_requires_agent_main_training_review', utc=now(), arms=results,
        additional_weighting_changes_actual_video_LoRA_L2=difference, video_LoRA_tensors=len(names),
        qualification_allocated_GPU_seconds=cost, new_rollouts=0, main_training_not_admitted=True, scheduler=states))
    (BASE / 'qualification_findings.md').write_text(
        '# 两组资格训练已完成，须审阅后决定主训练\n\n'
        f'两组各16更新和独立C0的512四窗口资格完成，全部恢复/无标签及loss-weight推理调用检查通过。224个共享video LoRA张量16步配对L2差{difference:.9g}，不是控制收益。\n\n'
        '4训练窗口、20验证窗口/10held-out episodes；不是全308训练episodes或142窗主验证。均匀Theia指标可比较，两个权重不同的训练alignment标量不能直接排名。保留所有真实点。\n\n'
        f'本资格分配GPU{cost}秒，0新策略rollout。20k主训练不自动准入。\n\n'
        '[实际曲线](qualification_learning/curves.png) · [全部数值与来源](qualification_learning/summary.json)。\n')


def main():
    torch.set_num_threads(1)
    while True:
        try:
            plan()
            jobs = json.loads((BASE / 'jobs.json').read_text())
            states = accounting(jobs)
            failed = {k: v for k, v in states.items() if v['state'].split()[0].rstrip('+') in
                {'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED'}}
            if failed:
                write(BASE / 'qualification_controller_status.json', dict(status='needs_recovery', utc=now(), scheduler=states,
                    failed=failed, no_GPU_restart=True, main_training_not_admitted=True))
                return
            if all(v['state'] == 'COMPLETED' and v['exit_code'] == '0:0' for v in states.values()):
                if not (BASE / 'qualification_learning/summary.json').exists(): analyze(jobs, states)
                write(BASE / 'qualification_controller_status.json', dict(status='completed_requires_agent_review', utc=now(),
                    scheduler=states, main_training_not_admitted=True, new_rollouts=0))
                return
            write(BASE / 'qualification_controller_status.json', dict(status='waiting_actual_qualification', utc=now(), scheduler=states,
                main_training_not_admitted=True, no_GPU_restart=True))
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            write(BASE / 'qualification_controller_status.json', dict(status='observation_error', utc=now(), error=str(error), no_GPU_restart=True))
        time.sleep(60)


if __name__ == '__main__':
    main()
