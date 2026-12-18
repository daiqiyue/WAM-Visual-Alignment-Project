"""Join already completed development subsets without pooling their clean cases."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/researcher_camera_completed_review')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = Path(__file__).resolve().parent
ARMS = ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage']
LABELS = ['No alignment', 'Theia patch', 'Relation', 'Cross-view', 'Temporal stage']


def main():
    plan = json.loads((BASE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    camera_base = ROOT / 'alignment/v57'
    completion = json.loads((camera_base / 'evaluation_completion.json').read_text())
    assert completion['status'] == 'completed' and completion['valid_new_rollouts'] == 150
    camera_summary = camera_base / 'results/summary.json'
    assert sha(camera_summary) == completion['summary_sha256']
    summary = json.loads(camera_summary.read_text())
    protocol = json.loads((camera_base / 'evaluation_plan.json').read_text())
    assert summary['plan_sha256'] == protocol['identity_sha256']
    old_path = ROOT / 'alignment/v35/all_seven_results/rollouts.csv'
    old = [r for r in csv.DictReader(old_path.open()) if r['arm'] in ARMS]
    camera_path = camera_base / 'results/rollouts.csv'
    camera = list(csv.DictReader(camera_path.open()))
    assert len(old) == 700 and len(camera) == 150
    assert len({(r['arm'], r['case_id']) for r in old}) == 700
    assert len({(r['arm'], r['case_id']) for r in camera}) == 150
    groups = [('Old clean', old, 'Clean', 20),
              ('Light', old, 'Light Conditions', 40),
              ('Background', old, 'Background Textures', 40),
              ('Sensor', old, 'Sensor Noise', 40),
              ('Paired clean / row0', camera, 'Clean', 10),
              ('Camera viewpoints', camera, 'Camera Viewpoints', 20)]
    rates = []
    for arm in ARMS:
        assert {r['checkpoint_sha256'] for r in old if r['arm'] == arm} == {protocol['models'][arm]['sha256']}
        assert {r['checkpoint_sha256'] for r in camera if r['arm'] == arm} == {protocol['models'][arm]['sha256']}
        for label, source, category, count in groups:
            selected = [r for r in source if r['arm'] == arm and r['category'] == category]
            assert len(selected) == count
            wins = sum(int(r['success']) for r in selected)
            rates.append(dict(arm=arm, subset=label, successes=wins, trials=count,
                              success_percent=100 * wins / count))
    # All cases, models and subsets are retained. No favorable selection or tuning.
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(5_000_000)
    out = SHARED / 'assets/cosmos_visual_alignment/three_methods_camera_review_20261116_v1'
    out.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(out, target_is_directory=True)
    with (out / 'success_rates.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rates[0]))
        writer.writeheader(); writer.writerows(rates)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    colors = ['#64748b', '#9fb8da', '#149d91', '#8b6bb8', '#df9633']
    for axis, subset, title in zip(axes, ['Paired clean / row0', 'Camera viewpoints'],
                                   ['Paired clean (10 cases)', 'Camera viewpoint OOD (20 cases)']):
        values = [next(r['success_percent'] for r in rates if r['arm'] == a and r['subset'] == subset) for a in ARMS]
        bars = axis.barh(np.arange(5), values, color=colors)
        axis.set(yticks=np.arange(5), yticklabels=LABELS, xlim=(0, 112), xlabel='Success rate (%)', title=title)
        axis.invert_yaxis(); axis.spines[['top', 'right']].set_visible(False)
        for bar, value in zip(bars, values):
            axis.text(value + 1.2, bar.get_y() + bar.get_height()/2, f'{value:.0f}%', va='center', fontsize=9)
    figure.suptitle('Locked 20k checkpoints · one training seed · LIBERO-10 / Long development subset')
    for suffix in ['png', 'pdf']:
        figure.savefig(out / ('camera_success_rates.' + suffix), dpi=160)
    plt.close(figure)
    effective = sum(x['seconds'] for x in summary['scheduler'].values())
    raw_cost = json.loads((ROOT / 'alignment/v42/recovery_startguard_20261116_v1/completed_cost_review.json').read_text())
    result = dict(status='completed_CPU_review', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], rates=rates,
        reused_old_rollouts=700, reused_new_camera_rollouts=150, new_rollouts=0, new_GPU_compute=0,
        actual_input_hashes={str(old_path.relative_to(ROOT)): sha(old_path),
                             str(camera_path.relative_to(ROOT)): sha(camera_path),
                             str(camera_summary.relative_to(ROOT)): sha(camera_summary)},
        camera_evaluation_effective_GPU_seconds=effective,
        camera_original_zero_action_failed_GPU_seconds=1141,
        camera_evaluation_including_failures_GPU_seconds=effective+1141,
        raw50k_evaluation_cost_review=raw_cost,
        actual_storage=storage, camera_pairs=summary['all_camera_pairs'],
        caveat='One training seed; exposed development subsets. Two different clean case sets kept separate. Not full or unseen LIBERO-Plus. No human video review claimed.')
    write(out / 'summary.json', result)
    lines = ['# 三种clean-only视觉对齐：旧视觉扰动与新增相机评测', '',
             '| 方法 | 旧clean | 光照 | 背景 | 传感器 | 新配对clean | 相机视角 |',
             '|---|---|---|---|---|---|---|']
    for arm, label in zip(ARMS, LABELS):
        values = [r for r in rates if r['arm'] == arm]
        lines.append('| '+label+' | '+' | '.join(f"{r['success_percent']:.1f}% ({r['successes']}/{r['trials']})" for r in values)+' |')
    lines += ['', '所有checkpoint同为锁定seed0/20k，逐一验证旧、新评测的权重SHA相同。后训练仅clean LIBERO10的308训练episodes；71独立episode-level验证。发布C0见过libero_all。三个方法独立训练，未将Plus图像、扰动算子或本次评测状态加入训练。', '',
              '相机每任务最低/最高可用难度各一例，按预锁规则选择，无成败筛选；难度是任务内层级。相机20变体已列为开发曝光。旧clean row7/8与新row0不能当作相同配对，故分栏、不混算。', '',
              '只有一个训练seed，以上是LIBERO-10/Long对应的已暴露开发子集，不能称完整/未见LIBERO-Plus；不根据本次结果选参数或checkpoint。配对得失完整保留在summary.json，不能把净成功数直接当作普遍显著性。', '',
              f'新增相机150案例的当前有效作业共{effective/3600:.4f} GPU小时，另加4次原0动作中断1141秒，总{(effective+1141)/3600:.4f}小时；本次CPU整理没有增加rollout/GPU计算。旧700结果复用，不重复计算其费用。', '',
              '[相机图表](results/camera_success_rates.png) · [各方法各子集分子分母](results/success_rates.csv) · [配对与证据](results/summary.json) · [150个新案例/视频](../v57/results/rollouts.csv)', '']
    (BASE / 'findings.md').write_text('\n'.join(lines))
    write(BASE / 'completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          summary_sha256=sha(out / 'summary.json')))
    print('Completed all five locked models, both separate clean sets and all four OOD categories; no new GPU/rollouts.')


if __name__ == '__main__':
    main()
