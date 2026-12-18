"""Compare only actually measured identical142-window validation points."""
import csv
import json
import os
from pathlib import Path
import subprocess
import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_v38_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v33.common import ROOT, SHARED, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v38'


def main():
    status = json.loads((BASE / 'baseline_curve142/status.json').read_text())
    assert status['status'] == 'completed' and status['completed_checkpoints'] == 4
    raw = subprocess.check_output(['sacct', '-j', str(status['job']), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode'], text=True, timeout=45)
    assert any(line.split('|')[:3] == [str(status['job']), 'COMPLETED', '0:0'] for line in raw.splitlines())
    measured, baseline, teacher = [], {}, {}
    for path in sorted((BASE / 'baseline_curve142').glob('validation_*.json')):
        record = json.loads(path.read_text())
        baseline[record['step']] = record['metrics']
    old5000 = ROOT / 'alignment/v37/outputs/baseline10000_attempt0/multilayer_baseline/seed0/validation_05000.json'
    baseline[5000] = json.loads(old5000.read_text())
    folder = BASE / 'outputs/theia5000_attempt0/agra_theia/seed0'
    complete_log = (folder / 'updates.jsonl').read_bytes().rpartition(b'\n')[0]
    last_step = json.loads(complete_log.splitlines()[-1])['step']
    for path in sorted(folder.glob('validation_*.json')):
        step = int(path.stem.split('_')[-1])
        if step <= last_step:
            teacher[step] = json.loads(path.read_text())
    samples = [row['sample'] for row in baseline[5000]['samples']]
    for method, points in [('baseline', baseline), ('Theia', teacher)]:
        for step, metrics in sorted(points.items()):
            assert metrics['windows'] == 142 and metrics['episodes'] == 71
            assert [row['sample'] for row in metrics['samples']] == samples
            measured.append(dict(method=method, step=step, action_FM=metrics['mean_action_loss'],
                alignment_cosine_loss=metrics.get('mean_alignment_loss')))
    paired = []
    for step in sorted(set(baseline) & set(teacher)):
        a, b = baseline[step], teacher[step]
        episodes = {}
        for first, second in zip(a['samples'], b['samples']):
            episodes.setdefault(first['sample'].split(':')[0], []).append(second['action_loss'] - first['action_loss'])
        assert len(episodes) == 71 and all(len(rows) == 2 for rows in episodes.values())
        paired.append(dict(step=step, baseline_FM=a['mean_action_loss'], Theia_FM=b['mean_action_loss'],
            relative_difference_percent=100 * (b['mean_action_loss'] / a['mean_action_loss'] - 1),
            lower_loss_episodes=int(sum(np.mean(values) < 0 for values in episodes.values())),
            higher_loss_episodes=int(sum(np.mean(values) > 0 for values in episodes.values()))))
    assert paired
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v38_theia_full_head/matched_early'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'matched_early').symlink_to(output, target_is_directory=True)
    with (output / 'measured_points.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(measured[0]))
        writer.writeheader()
        writer.writerows(measured)
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout='constrained')
    for method, points, color in [('No alignment', baseline, '#64748b'), ('Theia', teacher, '#2563eb')]:
        steps = sorted(points)
        axes[0].plot(steps, [points[step]['mean_action_loss'] for step in steps], 'o-', ms=3, label=method, color=color)
    steps = sorted(teacher)
    axes[1].plot(steps, [teacher[step]['mean_alignment_loss'] for step in steps], 'o-', ms=3, color='#2563eb')
    axes[0].set(title='Matched action validation', xlabel='Optimizer updates', ylabel='FM loss', yscale='log')
    axes[0].legend(fontsize=8)
    axes[1].set(title='Theia alignment only', xlabel='Optimizer updates', ylabel='Cosine loss')
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
    figure.suptitle('71 episodes /142 fixed windows · measured points only · no rollout result', fontsize=10)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('curves.' + suffix), dpi=160)
    plt.close(figure)
    result = dict(status='completed', utc=now(), paired=paired, measured=measured,
        baseline_prespecified_checkpoint_steps=[1000, 2000, 2500, 3500],
        old20_subset_checks=status['points'], all_points_retained=True,
        new_optimizer_updates=0, new_rollouts=0, script_sha256=sha(__file__),
        interpretation='same-budget fitting comparison only; not robustness or significance; unmatched points never interpolated')
    write(output / 'summary.json', result)
    lines = ['# 同142窗口的早期学习曲线', '',
        '补测4个预先固定的旧baseline，全部保留；未重训、未新增闭环rollout。Theia只纳入本次CPU快照前已经完成的验证点。', '',
        '| 更新步数 | 无对齐FM | Theia FM | 相对差 | 较低loss episodes |', '|---|---|---|---|---|']
    for row in paired:
        lines.append(f"| {row['step']} | {row['baseline_FM']:.6f} | {row['Theia_FM']:.6f} | {row['relative_difference_percent']:+.2f}% | {row['lower_loss_episodes']}/71 |")
    lines += ['', '没有对应测量的点保持缺失；图中的线只连接原始测量点，不将线段当成额外测量。不混用旧20窗口的均值。', '',
        '这些是相同固定噪声下的动作FM，不是物理动作误差或任务成功率，也不能直接称为OOD改善。主要5k审阅和20k比较规则不变。', '',
        '[图](matched_early/curves.png) · [全部实测点](matched_early/measured_points.csv) · [逐点与旧20子集一致性](matched_early/summary.json)', '']
    (BASE / 'matched_early_findings.md').write_text('\n'.join(lines))
    print(json.dumps(dict(status='completed', paired=paired)), flush=True)


if __name__ == '__main__':
    main()
