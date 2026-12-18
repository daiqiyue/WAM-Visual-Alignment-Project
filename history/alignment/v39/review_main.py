"""All paired5k clean validation, raw curves and task/episode accounting."""
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v39_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import SHARED, now, sha, write
from v34 import safe_storage
from .runtime import BASE, ARMS
from .train import location, plan
from .verify_main import audit_plan


def main():
    experiment, review = plan(), audit_plan()
    assert not (BASE / 'review5000.json').exists()
    proofs = {arm: json.loads((BASE / f'{arm}_5000_verified.json').read_text()) for arm in ARMS}
    assert all(p['status'] == 'completed' and p['target'] == 5000 for p in proofs.values())
    assert len({p['initial_actor_sha256'] for p in proofs.values()}) == 1
    assert len({p['initial_projector_sha256'] for p in proofs.values()}) == 1
    ids = {p[k] for p in proofs.values() for k in ['training_job', 'CPU_job']}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    scheduler = {parts[0]: dict(state=parts[1], exit_code=parts[2], seconds=int(parts[3]))
        for line in raw.splitlines() if (parts := line.split('|'))[0] in ids}
    assert set(scheduler) == ids
    assert all(s['state'] == 'COMPLETED' and s['exit_code'] == '0:0' for s in scheduler.values())
    values = {arm: json.loads((location(arm, 'train5000') / 'validation_05000.json').read_text()) for arm in ARMS}
    baseline, candidate = (values[arm] for arm in ARMS)
    assert [r['sample'] for r in baseline['samples']] == [r['sample'] for r in candidate['samples']]
    episodes = {}
    for a, b in zip(baseline['samples'], candidate['samples']):
        row = episodes.setdefault(a['sample'].split(':')[0], dict(task=a['task_index'], baseline=[], theia=[]))
        row['baseline'].append(a['action_loss']); row['theia'].append(b['action_loss'])
    paired = []
    for name, row in episodes.items():
        assert len(row['baseline']) == len(row['theia']) == 2
        a, b = float(np.mean(row['baseline'])), float(np.mean(row['theia']))
        paired.append(dict(episode=name, task=row['task'], baseline_FM=a, Theia_FM=b, difference=b-a))
    assert len(paired) == 71
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v39_semantic_bottleneck/review5000'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'review5000_results').symlink_to(output, target_is_directory=True)
    with (output / 'paired_validation_episodes.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0])); writer.writeheader(); writer.writerows(paired)
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout='constrained')
    for arm, label, color in zip(ARMS, ['Same structure / no alignment', 'Same structure / Theia'], ['#64748b', '#2563eb']):
        folder = location(arm, 'train5000')
        rows = [json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines()]
        points = proofs[arm]['validation_points']
        axes[0].plot([r['step'] for r in rows], [r['action_loss'] for r in rows], color=color, alpha=.15, lw=.3)
        smooth = np.convolve([r['action_loss'] for r in rows], np.ones(100)/100, mode='valid')
        axes[0].plot(range(100, 5001), smooth, color=color, lw=1, label=label)
        axes[1].plot([p['step'] for p in points], [p['action_FM'] for p in points], 'o-', ms=4, color=color, label=label)
        if arm == 'semantic_theia':
            axes[2].plot([p['step'] for p in points], [p['alignment_cosine_loss'] for p in points], 'o-', ms=4, color=color)
    axes[0].set(title='Action training', xlabel='Optimizer updates', ylabel='FM loss')
    axes[1].set(title='Action validation /142 windows', xlabel='Optimizer updates', ylabel='FM loss')
    axes[2].set(title='Theia validation only', xlabel='Optimizer updates', ylabel='Cosine loss')
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    for axis in axes:
        axis.spines[['top','right']].set_visible(False)
    figure.suptitle('Single seed · raw train points +100-update guide ·71 held-out episodes · no control claim', fontsize=9)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('curves.'+suffix), dpi=160)
    plt.close(figure)
    result = dict(status='completed_requires_agent_review', utc=now(), plan_sha256=experiment['identity_sha256'],
        review_plan_sha256=review['identity_sha256'], baseline_action_FM=baseline['mean_action_loss'],
        Theia_action_FM=candidate['mean_action_loss'],
        relative_difference_percent=100*(candidate['mean_action_loss']/baseline['mean_action_loss']-1),
        lower_loss_episodes=sum(row['difference'] < 0 for row in paired),
        higher_loss_episodes=sum(row['difference'] > 0 for row in paired), episodes=71, windows=142,
        Theia_alignment_cosine_loss=candidate['mean_alignment_loss'], proofs=proofs, scheduler=scheduler,
        new_rollouts=0, no_automatic_extension=True, no_robustness_or_significance_claim=True)
    write(BASE / 'review5000.json', result)
    lines = ['# 动作可见语义通道：同结构5k验证', '',
        f"无对齐FM={result['baseline_action_FM']:.6f}，Theia={result['Theia_action_FM']:.6f}，相对差{result['relative_difference_percent']:+.2f}%。Theia较低{result['lower_loss_episodes']}/71、较高{result['higher_loss_episodes']}/71。", '',
        '同一随机actor/P/bridge初始化、clean数据与学习率，两组只有Theia监督区别。此结果衡量拟合，不是闭环收益。原始训练点保留，100步平滑线只辅助阅读；20窗口资格验证与142窗口主验证分开。', '',
        '主训练独立从C0开始，未继承资格checkpoint。是否继续向预计划20k端点推进须审阅实际曲线和目标，不用Plus开发成绩选择checkpoint。', '',
        '[曲线](review5000_results/curves.png) · [逐episode](review5000_results/paired_validation_episodes.csv) · [完整核验](review5000.json)', '']
    (BASE / 'learning_progress.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status=result['status'], relative_difference_percent=result['relative_difference_percent'])), flush=True)


if __name__ == '__main__':
    main()
