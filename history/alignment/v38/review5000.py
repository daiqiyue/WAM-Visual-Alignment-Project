"""Predeclared CPU review of the matched5k validation; no automatic extension."""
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

from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v38'


def main():
    plan = json.loads((BASE / 'review5000_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    assert not (BASE / 'review5000.json').exists()
    proof = json.loads((BASE / 'endpoint_5000_verified.json').read_text())
    assert proof['status'] == 'completed' and proof['target'] == 5000
    assert proof['optimizer_RNG_next_update_exact'] and proof['inference_never_calls_label_teacher']
    jobs = json.loads((BASE / 'jobs.json').read_text())
    ids = {str(jobs[role]) for role in ['theia5000', 'verify5000', 'gradient_probe']}
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
        '--format=JobIDRaw,State,ExitCode,ElapsedRaw'], text=True, timeout=45)
    states = {p[0]: dict(state=p[1], exit_code=p[2], seconds=int(p[3]))
        for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(s['state'] == 'COMPLETED' and s['exit_code'] == '0:0' for s in states.values())
    baseline_path = Path(plan['baseline_validation'])
    assert sha(baseline_path) == plan['baseline_validation_sha256']
    baseline = json.loads(baseline_path.read_text())
    folder = BASE / 'outputs/theia5000_attempt0/agra_theia/seed0'
    candidate = json.loads((folder / 'validation_05000.json').read_text())
    assert candidate['windows'] == baseline['windows'] == 142
    assert candidate['episodes'] == baseline['episodes'] == 71
    assert [r['sample'] for r in candidate['samples']] == [r['sample'] for r in baseline['samples']]
    by_episode = {}
    for current, reference in zip(candidate['samples'], baseline['samples']):
        episode = current['sample'].split(':')[0]
        row = by_episode.setdefault(episode, dict(episode=episode, task=current['task_index'], baseline=[], candidate=[]))
        row['baseline'].append(reference['action_loss'])
        row['candidate'].append(current['action_loss'])
    episodes = []
    for row in by_episode.values():
        assert len(row['baseline']) == len(row['candidate']) == 2
        first, second = float(np.mean(row['baseline'])), float(np.mean(row['candidate']))
        episodes.append(dict(episode=row['episode'], task_index=row['task'], baseline_FM=first,
            Theia_FM=second, difference=second - first))
    points = [dict(step=int(path.stem.split('_')[-1]), **json.loads(path.read_text()))
        for path in sorted(folder.glob('validation_*.json'))]
    assert all(p['windows'] == 142 and p['episodes'] == 71 for p in points)
    safe_storage.BASE = BASE
    safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v38_theia_full_head/review5000'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'review5000_results').symlink_to(output, target_is_directory=True)
    with (output / 'paired_validation_episodes.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout='constrained')
    axes[0].plot([p['step'] for p in points], [p['mean_action_loss'] for p in points], 'o-', ms=3, label='Theia')
    axes[0].scatter([5000], [baseline['mean_action_loss']], marker='*', s=100, color='#64748b', label='Matched5k baseline')
    axes[0].set(title='Action validation', xlabel='Optimizer updates', ylabel='FM loss')
    axes[0].legend(fontsize=8)
    axes[1].plot([p['step'] for p in points], [p['mean_alignment_loss'] for p in points], 'o-', ms=3)
    axes[1].set(title='Theia patch validation', xlabel='Optimizer updates', ylabel='Cosine loss')
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
    figure.suptitle('71 held-out episodes /142 fixed windows · no OOD-success claim', fontsize=10)
    for suffix in ['png', 'pdf']:
        figure.savefig(output / ('curves.' + suffix), dpi=160)
    plt.close(figure)
    result = dict(status='completed_requires_agent_review', utc=now(), baseline_action_FM=baseline['mean_action_loss'],
        Theia_action_FM=candidate['mean_action_loss'],
        action_relative_difference_percent=100 * (candidate['mean_action_loss'] / baseline['mean_action_loss'] - 1),
        Theia_alignment_cosine_loss=candidate['mean_alignment_loss'],
        lower_loss_episodes=sum(r['difference'] < 0 for r in episodes),
        higher_loss_episodes=sum(r['difference'] > 0 for r in episodes), episodes=71, windows=142,
        validation_points=points, scheduler=states, endpoint_proof_sha256=sha(BASE / 'endpoint_5000_verified.json'),
        baseline_validation_sha256=sha(baseline_path), candidate_validation_sha256=sha(folder / 'validation_05000.json'),
        gradient_evidence='gradient_probe_result.json', new_rollouts=0,
        decision='No automatic10k/15k/20k extension; review fitting, target correspondence and gradient strength first',
        no_control_or_significance_claim=True, script_sha256=sha(__file__))
    write(BASE / 'review5000.json', result)
    text = ['# 同架构Theia的5k验证审阅', '',
        f"相同142窗口/71独立episodes：无对齐FM={result['baseline_action_FM']:.6f}，Theia={result['Theia_action_FM']:.6f}，相对差{result['action_relative_difference_percent']:+.2f}%。", '',
        f"逐episode平均：Theia较低{result['lower_loss_episodes']}/71、较高{result['higher_loss_episodes']}/71。两个噪声/窗口不能当成独立示范，表中每episode合并两个固定时间点。", '',
        f"Theia辅助cosine loss={result['Theia_alignment_cosine_loss']:.6f}；无对齐没有这个预测头，不把它画成零loss或作跨教师排名。", '',
        '这里只是动作/表示拟合证据，没有新增闭环rollout。不得据此宣布OOD鲁棒性改善，或从暴露测试中挑checkpoint。下一段训练需要代理结合完整原始曲线与真实梯度审阅，不需要用户重复批准已授权范围。', '',
        '[原始曲线](review5000_results/curves.png) · [逐episode配对](review5000_results/paired_validation_episodes.csv) · [梯度实测](gradient_findings.md)', '']
    (BASE / 'learning_progress.md').write_text('\n'.join(text))
    print(json.dumps(dict(status=result['status'], action_relative_difference_percent=result['action_relative_difference_percent'])), flush=True)


if __name__ == '__main__':
    main()
