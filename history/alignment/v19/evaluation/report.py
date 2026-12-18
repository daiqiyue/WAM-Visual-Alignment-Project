"""Audit40 new and80 reused controls, preserve every paired gain/loss and real cost."""
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case, paired, write_csv
from v16.evaluation.report import account
from v16.evaluation.common import selected_plan as memory_plan
from v18.evaluation_sharded.common import selected_plan as high_plan
from .common import ROOT, BASE, HERE, MODES, selected_plan, source_gate, shard_out, model_out, read, sha
from .plots import ORDER, LABELS, GROUPS, plot


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    assert not (HERE / 'summary.json').exists()
    plan = selected_plan()
    _, source = source_gate()
    jobs = read(HERE / 'jobs.json')['jobs']
    model = plan['models'][0]
    rows, values, latency, costs, restores = [], {}, [], [], []
    mapping = {r['case_id']: r for r in read(ROOT / 'alignment/v18/post_analysis_revision1/case_mapping.json')['cases']}

    def collect(selected, specification, output, case, setting, origin, execution_shard):
        row, value = audit_case(selected, specification, output, case)
        details = mapping[case['case_id']]
        row.update(setting=setting, model=specification['mode'], training_seed=0, source=origin, execution_shard=execution_shard,
                   perturbation_suffix=details['perturbation_suffix'], benchmark_difficulty_level=details['benchmark_difficulty_level'],
                   optical_family=details['optical_family'], optical_severity=details['optical_severity'])
        assert (setting, case['case_id']) not in values
        rows.append(row)
        values[setting, case['case_id']] = value

    for shard in range(4):
        job = account(jobs[str(shard)]['GPU'])
        assert job['state'] in ['COMPLETED', 'TIMEOUT']
        costs.append(job)
        out = shard_out(shard)
        status = read(out / 'status.json')
        restore = read(out / 'checkpoint_restore_exact.json')
        assert status['completed_trials'] == status['planned_trials'] == len(status['results']) == 10
        assert status['status'] == 'completed' or job['state'] == 'TIMEOUT'
        assert {r['case_id'] for r in status['results']} == set(source['shards'][shard]['case_ids'])
        assert restore['passed'] and restore['tensors'] == 340 and restore['checkpoint_step'] == 5000
        assert restore['loss_only_head_removed_after_restore']
        restores.append(dict(shard=shard, **restore))
        profile = status.get('neural_chunk_latency_seconds', {})
        latency.append(dict(setting=ORDER[2], shard=shard, GPU_job=job['job_id'], median_native_chunk_seconds=profile.get('median'),
                            measured_chunks=profile.get('count'), parent_policy_peak_allocated_bytes=status.get('parent_policy_peak_allocated_bytes'),
                            scope=profile.get('scope', 'unavailable'), online_external_teacher=False, pooled_median='unavailable; raw chunk timings not stored'))
        for case in plan['cases']:
            if case['case_id'] in source['shards'][shard]['case_ids']:
                collect(plan, model, out, case, ORDER[2], 'new v19 weight-only fixed5000 exposed development', shard)
                parent = model_out() / case['suite']
                parent.mkdir(parents=True, exist_ok=True)
                alias = parent / case['case_id']
                actual = (out / case['suite'] / case['case_id']).resolve()
                if alias.is_symlink():
                    assert alias.resolve() == actual
                else:
                    assert not alias.exists()
                    alias.symlink_to(actual, target_is_directory=True)
    old = memory_plan()
    high = high_plan()
    assert old['cases'] == high['cases'] == plan['cases']
    old_model = next(m for m in old['models'] if m['mode'] == 'native_official_memory')
    high_model = next(m for m in high['models'] if m['mode'] == MODES[0])
    for case in plan['cases']:
        collect(old, old_model, ROOT / 'alignment/v16/outputs/native_eval5000_attempt0/native_official_memory/seed0', case,
                ORDER[0], 'reused unchanged v16 Memory5000 seed0', 'original_unsplit')
        shard = next(s['shard'] for s in source['shards'] if case['case_id'] in s['case_ids'])
        collect(high, high_model, ROOT / f'alignment/v18/outputs/sharded_eval5000_attempt0/{MODES[0]}/seed0/shard{shard:02d}', case,
                ORDER[1], 'reused unchanged v18 Memory+Theia5000 seed0', shard)
    assert len(rows) == len(values) == 120
    pairs = []
    for label, control in [('lower_weight_vs_original_weight', ORDER[1]), ('lower_weight_vs_no_Theia', ORDER[0])]:
        for case in plan['cases']:
            row = paired(values[control, case['case_id']], values[ORDER[2], case['case_id']], case, control)
            row.update(comparison_factor=label, method=ORDER[2], training_seed=0)
            pairs.append(row)

    def member(row, group):
        return row['suite'] == 'plus' if group == 'OOD' else row['category'] == plan['category_display_map'][group]

    rates, differences = [], []
    rng = np.random.default_rng(source['task_bootstrap']['seed'])
    draws = rng.integers(0, 10, (source['task_bootstrap']['repeats'], 10))
    for setting in ORDER:
        for group in GROUPS:
            part = [r for r in rows if r['setting'] == setting and member(r, group)]
            assert len(part) == (30 if group == 'OOD' else 10)
            successes = sum(r['success'] for r in part)
            rates.append(dict(setting=setting, group=group, successes=successes, trials=len(part), rate=successes / len(part)))
    for label in ['lower_weight_vs_original_weight', 'lower_weight_vs_no_Theia']:
        for group in GROUPS:
            part = [p for p in pairs if p['comparison_factor'] == label and member(p, group)]
            delta = np.array([sum(int(p['method_success']) - int(p['control_success']) for p in part if p['task_index'] == t) for t in range(10)])
            den = np.array([sum(p['task_index'] == t for p in part) for t in range(10)])
            assert np.all(den > 0)
            samples = 100 * delta[draws].sum(1) / den[draws].sum(1)
            differences.append(dict(comparison_factor=label, group=group, cases=len(part), difference_pp=100 * delta.sum() / den.sum(),
                                    descriptive_task_percentile2p5_pp=float(np.percentile(samples, 2.5)), descriptive_task_percentile97p5_pp=float(np.percentile(samples, 97.5)),
                                    gains=[p['case_id'] for p in part if p['comparison'] == 'gain'], losses=[p['case_id'] for p in part if p['comparison'] == 'loss']))
    training = read(BASE / 'training_jobs.json')['jobs']
    for key in ['GPU_zero16_and_weight_tenth16', 'GPU_independent_C0_full5000']:
        value = account(training[key])
        assert value['state'] == 'COMPLETED' and value['exit_code'] == '0:0'
        costs.append(value)
    assert len(costs) == len({r['job_id'] for r in costs}) == 6
    write_csv(HERE / 'by_case.csv', rows)
    write_csv(HERE / 'paired_cases.csv', pairs)
    write_csv(HERE / 'success_rates.csv', rates)
    write_csv(HERE / 'paired_differences.csv', differences)
    write_csv(HERE / 'inference_per_shard.csv', latency)
    storage = read(ROOT / 'alignment/v6/storage.json')
    figures = Path(storage['assets_root']) / f'figures/v19_weight_tenth/CPU_{os.environ["SLURM_JOB_ID"]}'
    plot(figures, rates, rows, plan['cases'], plan['category_display_map'])
    result = dict(status='completed40_new_plus80_reused_exposed_development', CPU_job=os.environ['SLURM_JOB_ID'],
                  checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), training_plan_sha256=plan['identity_sha256'], evaluation_source_sha256=source['identity_sha256'],
                  new_valid_trials=40, reused_valid_trials=80, training_seed=0, independent_task_init_groups=10,
                  summary=rates, paired_differences=differences, actual5000_head_removal_and340_tensor_restore_per_shard=restores,
                  new_GPU_accounting=costs, total_new_v19_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs),
                  previous_cohort_cost='v18:23704 GPU seconds including successful and failed diagnostics, v16 reference19050 separately; reused, not charged again',
                  policy_failures=sum(not r['success'] for r in rows), new_policy_failures=sum(not r['success'] for r in rows if r['setting'] == ORDER[2]),
                  valid_infrastructure_errors=0, figures=str(figures), AI_image_review='pending actual inspection', human_reviews=0,
                  online_external_teacher=False, formal_or_reserved=False, goal_achieved=False,
                  metadata_sha256={r['metadata']: sha(r['metadata']) for r in rows},
                  limits='One training seed and40 exposed development cases/10 task-init groups, known augmentation families; not full LIBERO-Plus or unseen-family/state proof. Bootstrap is descriptive, not a calibrated significance claim. Fixed5000, no outcome-selected checkpoint, all gains/losses retained.')
    (HERE / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# v19：Theia权重十分之一的单因素检查', '', result['limits'], '', '| Setting | Clean | OOD | Light | Background | Sensor |', '|---|---:|---:|---:|---:|---:|']
    for setting, label in zip(ORDER, LABELS):
        cells = []
        for group in GROUPS:
            row = next(r for r in rates if r['setting'] == setting and r['group'] == group)
            cells.append(f'{row["successes"]}/{row["trials"]} ({100*row["rate"]:.1f}%)')
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '40新+80旧逐案例审计通过，80个配对起点/首输入/RNG规则精确核对。执行后状态自然分歧。所有520步失败保留，无策略失败重跑。新模型独立C0，不继承旧训练。',
              '只有Theia权重1.7419→0.17419；Memory0.1、teacher/H17当前patch、head/LoRA/原FM/LR/global clip/数据顺序相同。新模型340张量实际恢复后移除loss head，四组均检查；执行无Theia encoder。',
              '', '## 原始配对变化', '', json.dumps(differences, ensure_ascii=False, indent=2), '',
              f'新cohort六个GPU作业共{result["total_new_v19_GPU_seconds"]}秒；旧v18/v16成本不重记。四组latency分别报告，未保存raw chunk timings所以pooled median unavailable。',
              '未见新结果前固定全部案例和5000 checkpoint；本次仅开发实验，v3final未重跑、140预留未运行、没有新三seed。']
    (HERE / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['metadata_sha256', 'actual5000_head_removal_and340_tensor_restore_per_shard']}, indent=2))


if __name__ == '__main__':
    main()
