"""CPU verification of all prelocked arithmetic and offline action observations."""
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess

from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v75_memory_precision'


def main():
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    for relative, expected in p['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    for model in p['models'].values():
        assert sha(model['checkpoint']) == model['sha256'] and model['step'] == 2500
    receipt = json.loads((BASE / 'submission.json').read_text())
    job = str(receipt['GPU_job'])
    accounting = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job,
        '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'], text=True)
    actual = next(s.split('|') for s in accounting.splitlines() if s.split('|')[0] == job)
    assert actual[1:3] == ['COMPLETED', '0:0']
    link = json.loads((BASE / 'GPU_completed.json').read_text())
    assert link['status'] == 'completed' and sha(link['result']) == link['sha256']
    result = json.loads(Path(link['result']).read_text())
    assert result['status'] == 'completed' and result['plan_sha256'] == p['identity_sha256']
    assert result['resources']['job'] == job and 'L40S' in result['resources']['hardware']
    assert result['native_C0_parity']['passed'] and result['native_C0_parity']['normalized_actions_bitexact']
    assert result['new_training_updates'] == result['new_scored_rollouts'] == 0
    assert result['precision_unchanged'] and result['residual_gain_unchanged'] and result['teacher_absent']
    assert result['runtime_policy_calls'] == 48 and result['unique_train_windows'] == 4
    assert [r['case'] for r in result['cases']] == p['case_order']
    assert all(r['model_weights_unchanged'] for r in result['cases'])
    samples = {r['index']: r['sample'] for r in json.loads((ROOT /
        'alignment/v72_native_anchor/calibration_completed.json').read_text())['measurements']}
    expected = {(case, index, reader, t, camera) for case in p['case_order'] for index in p['train_indices']
        for reader in range(8) for t in range(2) for camera in ['external', 'wrist']}
    observed = {(r['case'], r['train_index'], r['reader_index'], r['latent_time'], r['camera']) for r in result['rows']}
    assert expected == observed and len(result['rows']) == 512
    for r in result['rows']:
        assert r['sample'] == samples[r['train_index']] and r['base_postblock'] == 17
        assert r['residual_source_postblock'] == p['residual_source_layers'][r['reader_index']]
        assert r['actual_memory_dtype'] == 'torch.bfloat16' and r['elements'] == 401408
        assert 0 <= r['BF16_add_changed_elements'] <= r['FP32_add_changed_elements'] <= r['nonzero_residual_elements'] <= r['elements']
        assert r['nonzero_residual_swallowed_elements'] == r['nonzero_residual_elements'] - r['BF16_add_changed_elements']
        for key in ['raw_RMS', 'raw_median_abs', 'residual_RMS', 'actual_delta_RMS', 'arithmetic_error_RMS']:
            assert math.isfinite(r[key]) and r[key] >= 0
        if r['case'] == 'C0future':
            assert r['residual_RMS'] == r['actual_delta_RMS'] == r['arithmetic_error_RMS'] == 0
            assert r['nonzero_residual_elements'] == r['BF16_add_changed_elements'] == 0
    expected_obs = {(case, index) for case in p['case_order'] for index in p['train_indices']}
    assert {(r['case'], r['train_index']) for r in result['observations']} == expected_obs
    assert len(result['observations']) == 16
    for r in result['observations']:
        assert r['sample'] == samples[r['train_index']]
        assert r['native_repeated_physical_actions_exact'] and r['base_only_retains_both_native_time_slots']
        assert len(r['native_actions']) == len(r['base_only_actions']) == 8
        diffs = [a-b for aa, bb in zip(r['native_actions'], r['base_only_actions'])
            for a, b in zip(aa, bb)]
        assert len(diffs) == 56 and all(math.isfinite(d) for d in diffs)
        assert math.isclose(math.sqrt(sum(d*d for d in diffs)/56), r['action_delta_RMS'], rel_tol=1e-5, abs_tol=1e-12)
        assert math.isclose(max(abs(d) for d in diffs), r['action_delta_max_abs'], rel_tol=1e-5, abs_tol=1e-12)
        if r['case'] == 'C0future':
            assert all(d == 0 for d in diffs)
    summaries = []
    for case in p['case_order']:
        rows = [r for r in result['rows'] if r['case'] == case]
        obs = [r for r in result['observations'] if r['case'] == case]
        elements = sum(r['elements'] for r in rows)
        nonzero = sum(r['nonzero_residual_elements'] for r in rows)
        summaries.append(dict(case=case, fixed_windows=4, arithmetic_rows=128,
            tensor_elements=elements, nonzero_residual_elements=nonzero,
            BF16_changed_fraction=sum(r['BF16_add_changed_elements'] for r in rows)/elements,
            FP32_reference_changed_fraction=sum(r['FP32_add_changed_elements'] for r in rows)/elements,
            swallowed_nonzero_fraction=sum(r['nonzero_residual_swallowed_elements'] for r in rows)/nonzero if nonzero else None,
            raw_RMS_median=statistics.median(r['raw_RMS'] for r in rows),
            raw_median_abs_median=statistics.median(r['raw_median_abs'] for r in rows),
            residual_RMS_median=statistics.median(r['residual_RMS'] for r in rows),
            actual_delta_RMS_median=statistics.median(r['actual_delta_RMS'] for r in rows),
            physical_action_delta_RMS_median=statistics.median(r['action_delta_RMS'] for r in obs),
            physical_action_delta_max_abs=max(r['action_delta_max_abs'] for r in obs)))
    safe_storage.BASE = BASE
    capacity = safe_storage.storage_check(2_000_000)
    out = SHARED / 'assets/cosmos_visual_alignment/v75_memory_precision/results'
    out.mkdir(exist_ok=False)
    for name, values in [('arithmetic.csv', result['rows']), ('observations.csv', result['observations'])]:
        with (out / name).open('x') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    report = dict(status='completed_GPU_CPU_verified', utc=now(), GPU_job=int(job),
        allocated_GPU_seconds=int(actual[3]), allocation=actual[4], summaries=summaries,
        plan_sha256=p['identity_sha256'], source_result_sha256=link['sha256'],
        CPU_analysis_source_sha256=sha(__file__), capacity=capacity,
        new_training_updates=0, new_scored_rollouts=0,
        limitations='Four clean windows, all comparisons on L40S. Element counts are arithmetic denominators, not independent demos. FP32 sum and base_only action differences do not establish BF16 as root cause, policy benefit, or H100 rollout success.')
    write(out / 'summary.json', report)
    if not (BASE / 'results').exists():
        (BASE / 'results').symlink_to(out, target_is_directory=True)
    write(BASE / 'CPU_verified.json', dict(status='completed', utc=now(), GPU_job=int(job),
        summary=str(out / 'summary.json'), summary_sha256=sha(out / 'summary.json'), new_training_updates=0, new_scored_rollouts=0))
    lines = ['# 多层残差的实际BF16加法与动作使用', '',
        'L40S完整C0/native parity、三个2500状态strict恢复、GPU及独立CPU核验完成。4个固定clean训练窗，0训练更新、0闭环rollout。', '',
        '| 状态 | BF16发生变化元素 | FP32加法参考 | 非零残差被加法吞掉 | native与base_only动作RMS中位数 |',
        '|---|---|---|---|---|']
    for r in summaries:
        swallowed = '—' if r['swallowed_nonzero_fraction'] is None else f"{100*r['swallowed_nonzero_fraction']:.2f}%"
        lines.append(f"| {r['case']} | {100*r['BF16_changed_fraction']:.2f}% | {100*r['FP32_reference_changed_fraction']:.2f}% | {swallowed} | {r['physical_action_delta_RMS_median']:.6g} |")
    lines += ['', '元素比例不是独立样本成功率。base_only去掉全部额外多层残差，仍含H17的当前与future-noise位置，不叫去掉future。', '',
        '固定观察动作有变化，不等于闭环有净收益；部分舍入也不足以确定BF16是loss平坦/OOD失败的根因。FP32参考不进入actor，未改gain、归一化或推理precision。', '',
        '全部reader/时间/相机正负结果见[原始加法](results/arithmetic.csv)、[动作观察](results/observations.csv)。']
    (BASE / 'findings.md').write_text('\n'.join(lines)+'\n')
    print('All512 arithmetic rows and16 physical-action observations verified', flush=True)


if __name__ == '__main__':
    main()
