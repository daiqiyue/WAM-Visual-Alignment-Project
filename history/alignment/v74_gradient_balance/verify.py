"""CPU audit and descriptive reduction of actual zero-update GPU gradients."""
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess

from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v74_gradient_balance'


def close(a, b):
    return math.isclose(a, b, rel_tol=2e-5, abs_tol=1e-12)


def main():
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    for relative, expected in p['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    for model in p['models'].values():
        assert sha(model['checkpoint']) == model['sha256']
    receipt = json.loads((BASE / 'submission.json').read_text())
    assert receipt['status'] == 'submitted' and receipt['plan_sha256'] == p['identity_sha256']
    job = str(receipt['GPU_job'])
    accounting = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job,
        '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'], text=True)
    row = next(s.split('|') for s in accounting.splitlines() if s.split('|')[0] == job)
    assert row[1:3] == ['COMPLETED', '0:0'], 'Actual GPU must complete successfully before analysis'
    link = json.loads((BASE / 'GPU_completed.json').read_text())
    assert link['status'] == 'completed' and sha(link['result']) == link['sha256']
    result = json.loads(Path(link['result']).read_text())
    assert result['status'] == 'completed' and str(result['GPU_job']) == job
    assert result['plan_sha256'] == p['identity_sha256']
    assert result['readout_unchanged'] and result['no_optimizer_constructed'] and result['no_optimizer_step']
    assert result['new_training_updates'] == result['new_scored_rollouts'] == 0
    assert [c['case'] for c in result['cases']] == p['case_order']
    assert all(c['unchanged_trainable_weights'] for c in result['cases'])
    expected_samples = {x['index']: x['sample'] for x in json.loads(
        (ROOT / 'alignment/v72_native_anchor/calibration_completed.json').read_text())['measurements']}
    assert set(expected_samples) == set(p['train_indices'])
    expected = {(case, index) for case in p['case_order'] for index in p['train_indices']}
    measured = {(r['case'], r['train_index']) for r in result['rows']}
    assert expected == measured and len(result['rows']) == 12
    assert result['groups']['all_trainables']['tensors'] == 336
    assert result['groups']['all_trainables']['parameters'] == 8160256
    flat = []
    for r in result['rows']:
        assert r['sample'] == expected_samples[r['train_index']]
        assert math.isfinite(r['action_loss']) and math.isfinite(r['own_alignment_loss'])
        if r['video_objective_eligible']:
            assert r['video_loss'] is not None and math.isfinite(r['video_loss'])
        else:
            assert r['video_loss'] is None
        for name, s in r['groups'].items():
            assert all(v is None or math.isfinite(v) for v in s.values())
            assert all(s[key] >= 0 for key in ['action_norm', 'video_norm', 'alignment_unweighted_norm',
                'alignment_weighted_norm', 'action_plus_video_norm'])
            assert close(s['alignment_weighted_norm'], p['alignment_weight'] * s['alignment_unweighted_norm'])
            for key in ['cosine_action_video', 'cosine_action_alignment', 'cosine_video_alignment']:
                assert s[key] is None or -1.0001 <= s[key] <= 1.0001
            if not r['video_objective_eligible']:
                assert s['video_norm'] == 0
            ratio = s['alignment_weighted_norm'] / s['action_plus_video_norm'] if s['action_plus_video_norm'] else None
            assert (ratio is None and s['weighted_alignment_to_action_plus_video'] is None) or close(ratio, s['weighted_alignment_to_action_plus_video'])
            flat.append(dict(case=r['case'], arm=r['arm'], train_index=r['train_index'], sample=r['sample'],
                parameter_group=name, video_eligible=r['video_objective_eligible'], **s))
        assert r['groups']['action_LoRA']['alignment_unweighted_norm'] == 0
        assert r['groups']['shared_video_bridge']['alignment_unweighted_norm'] > 0
        for metric in ['action_norm', 'video_norm', 'alignment_unweighted_norm']:
            total = sum(r['groups'][g][metric] ** 2 for g in ['video_LoRA', 'bridge', 'action_LoRA']) ** .5
            assert close(total, r['groups']['all_trainables'][metric])
    summaries = []
    for case in p['case_order']:
        for group in result['groups']:
            rows = [r for r in flat if r['case'] == case and r['parameter_group'] == group]
            values = {metric: [r[metric] for r in rows if r[metric] is not None]
                for metric in result['rows'][0]['groups'][group]}
            summaries.append(dict(case=case, parameter_group=group, windows=4,
                statistics={key: None if not value else dict(median=statistics.median(value), minimum=min(value), maximum=max(value))
                    for key, value in values.items()},
                video_alignment_negative_cosine_windows=sum(r['cosine_video_alignment'] is not None and
                    r['cosine_video_alignment'] < 0 for r in rows)))
    safe_storage.BASE = BASE
    capacity = safe_storage.storage_check(2_000_000)
    out = SHARED / 'assets/cosmos_visual_alignment/v74_gradient_balance/results'
    out.mkdir(exist_ok=False)
    with (out / 'gradient_components.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    report = dict(status='completed_GPU_CPU_verified', utc=now(), GPU_job=int(job),
        allocated_GPU_seconds=int(row[3]), allocation=row[4], source_result_sha256=link['sha256'],
        plan_sha256=p['identity_sha256'], CPU_analysis_source_sha256=sha(__file__), summaries=summaries,
        fixed_unique_train_windows=4, checkpoint_cases=3, gradient_measurements=12,
        new_training_updates=0, new_scored_rollouts=0, capacity=capacity,
        limitations='Local raw-gradient geometry, not AdamW parameter influence, BF16 rounding, global loss convergence or OOD success. No automatic changes to running v72.')
    write(out / 'summary.json', report)
    if not (BASE / 'results').exists():
        (BASE / 'results').symlink_to(out, target_is_directory=True)
    write(BASE / 'CPU_verified.json', dict(status='completed', utc=now(), GPU_job=int(job),
        summary=str(out / 'summary.json'), summary_sha256=sha(out / 'summary.json'), new_training_updates=0, new_scored_rollouts=0))
    lines = ['# 固定clean窗口的目标梯度诊断', '',
        '实际GPU与独立CPU核验完成。4个固定训练窗、3个模型状态；12次测量不是12个独立示范。0优化器更新、0rollout。', '',
        '| 状态 | 参数组 | 加权对齐/(动作+视频)范数：中位数[min,max] | 视频-对齐cos中位数 | 负cos窗口 |',
        '|---|---|---|---|---|']
    for s in summaries:
        if s['parameter_group'] not in ['video_LoRA', 'shared_video_bridge']:
            continue
        x = s['statistics']['weighted_alignment_to_action_plus_video']
        value = 'unavailable' if x is None else f"{x['median']:.6g} [{x['minimum']:.6g},{x['maximum']:.6g}]"
        c = s['statistics']['cosine_video_alignment']
        cosine = 'unavailable' if c is None else f"{c['median']:.6g}"
        lines.append(f"| {s['case']} | {s['parameter_group']} | {value} | {cosine} | {s['video_alignment_negative_cosine_windows']}/4 |")
    lines += ['', '这些数字不能直接解释AdamW实际步长、BF16变化或OOD因果收益；不自动修改λ、教师、动作头、LR或原20k对照。', '',
        '完整正负夹角及范数保留于[逐窗口](results/gradient_components.csv)，不按有利结果删窗口。']
    (BASE / 'findings.md').write_text('\n'.join(lines) + '\n')
    print('Verified actual zero-update gradients and all12 fixed measurements', flush=True)


if __name__ == '__main__':
    main()
