"""Actual160-trial audit, matched contrasts, fixed priority and complete cohort cost."""
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case, paired, write_csv
from v16.evaluation.report import account
from v16.evaluation.common import selected_plan as old_plan
from .common import (ROOT, BASE, HERE, MODES, ORDER, LABELS, GROUPS, COMPARISONS,
                     selected_plan, source_gate, shard_out, model_out, read, sha)
from .plots import plot


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    assert not (HERE / 'summary.json').exists()
    plan = selected_plan()
    _, source = source_gate()
    jobs = read(HERE / 'jobs.json')['jobs']
    preflight = read(HERE / 'CPU_preflight.json')
    assert preflight['passed']
    for record in preflight['reference_metadata']:
        assert sha(record['metadata']) == record['metadata_sha256']
    rows, values, costs, restores, latency = [], {}, [], [], []
    mapping = {c['case_id']: c for c in read(ROOT / 'alignment/v18/post_analysis_revision1/case_mapping.json')['cases']}

    def collect(selected, spec, out, case, setting, origin):
        row, value = audit_case(selected, spec, out, case)
        details = mapping[case['case_id']]
        row.update(setting=setting, training_seed=0, source=origin,
            perturbation_suffix=details['perturbation_suffix'],
            benchmark_difficulty_level=details['benchmark_difficulty_level'],
            optical_family=details['optical_family'], optical_severity=details['optical_severity'])
        assert (setting, case['case_id']) not in values
        rows.append(row)
        values[setting, case['case_id']] = value

    for mode, setting in zip(MODES, ORDER[2:]):
        model = next(m for m in plan['models'] if m['mode'] == mode)
        for shard in range(4):
            job = account(jobs[mode][str(shard)]['GPU'])
            assert job['state'] in ['COMPLETED', 'TIMEOUT']
            if job['state'] == 'COMPLETED':
                assert job['exit_code'] == '0:0'
            costs.append(job)
            out = shard_out(mode, shard)
            status = read(out / 'status.json')
            restore = read(out / 'checkpoint_restore_exact.json')
            assert status['completed_trials'] == status['planned_trials'] == len(status['results']) == 10
            assert status['status'] == 'completed' or job['state'] == 'TIMEOUT'
            assert {r['case_id'] for r in status['results']} == set(source['shards'][shard]['case_ids'])
            assert restore['passed'] and restore['tensors'] == 336 and restore['checkpoint_step'] == 5000
            assert restore['strict_original_initialization_and_sources']
            assert restore['no_loss_only_head_present'] and restore['no_added_online_teacher_or_projector']
            restores.append(dict(mode=mode, shard=shard, **restore))
            profile = status.get('neural_chunk_latency_seconds', {})
            latency.append(dict(setting=setting, shard=shard, GPU_job=job['job_id'],
                median_native_chunk_seconds=profile.get('median'), measured_chunks=profile.get('count'),
                parent_policy_peak_allocated_bytes=status.get('parent_policy_peak_allocated_bytes'),
                scope=profile.get('scope', 'unavailable'), online_external_teacher=False,
                pooled_median='unavailable; raw chunk timings not stored'))
            for case in plan['cases']:
                if case['case_id'] not in source['shards'][shard]['case_ids']:
                    continue
                collect(plan, model, out, case, setting, 'new v21 independent C0 seed0 fixed5000 exposed development')
                parent = model_out(mode) / case['suite']
                parent.mkdir(parents=True, exist_ok=True)
                alias, actual = parent / case['case_id'], (out / case['suite'] / case['case_id']).resolve()
                if alias.is_symlink():
                    assert alias.resolve() == actual
                else:
                    assert not alias.exists()
                    alias.symlink_to(actual, target_is_directory=True)
    old = old_plan()
    assert old['cases'] == plan['cases']
    for mode, setting in zip(MODES, ORDER[:2]):
        model = next(m for m in old['models'] if m['mode'] == mode)
        out = ROOT / 'alignment/v16/outputs/native_eval5000_attempt0' / mode / 'seed0'
        for case in old['cases']:
            collect(old, model, out, case, setting, 'read-only reused original v16 seed0 fixed5000')
    assert len(rows) == len(values) == 160
    pairs = []
    for control, method in COMPARISONS:
        for case in plan['cases']:
            pairs.append(dict(paired(values[control, case['case_id']], values[method, case['case_id']], case, control),
                              method=method, training_seed=0))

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
    for control, method in COMPARISONS:
        for group in GROUPS:
            part = [p for p in pairs if p['control'] == control and p['method'] == method and member(p, group)]
            delta = np.array([sum(int(p['method_success']) - int(p['control_success']) for p in part if p['task_index'] == t)
                              for t in range(10)])
            den = np.array([sum(p['task_index'] == t for p in part) for t in range(10)])
            assert np.all(den > 0)
            samples = 100 * delta[draws].sum(1) / den[draws].sum(1)
            differences.append(dict(control=control, method=method, group=group, cases=len(part),
                difference_pp=100 * delta.sum() / den.sum(),
                descriptive_task_percentile2p5_pp=float(np.percentile(samples, 2.5)),
                descriptive_task_percentile97p5_pp=float(np.percentile(samples, 97.5)),
                gains=[p['case_id'] for p in part if p['comparison'] == 'gain'],
                losses=[p['case_id'] for p in part if p['comparison'] == 'loss'],
                net_positive_tasks=np.flatnonzero(delta > 0).tolist(), net_negative_tasks=np.flatnonzero(delta < 0).tolist()))
    interactions = []
    for group in GROUPS:
        effects = {(r['control'], r['method']): r['difference_pp'] for r in differences if r['group'] == group}
        interactions.append(dict(group=group, descriptive_difference_in_differences_pp=
            effects['new_aug', 'new_memory'] - effects['old_aug', 'old_memory'],
            interpretation='Adaptive single-seed exposed development factorial; not a single-loss general causal effect'))
    priority = []
    for control, key in [('new_aug', 'memory_vs_new_matched_aug'), ('old_memory', 'memory_vs_original_Memory')]:
        rule = source['replication_priority'][key]
        result = next(r for r in differences if r['control'] == control and r['method'] == 'new_memory' and r['group'] == 'OOD')
        clean = next(r for r in differences if r['control'] == control and r['method'] == 'new_memory' and r['group'] == 'Clean')
        net = len(result['gains']) - len(result['losses'])
        passed = net >= rule['minimum_net_OOD_gains'] and len(result['net_positive_tasks']) >= rule['minimum_net_positive_tasks'] and clean['difference_pp'] >= 0
        priority.append(dict(comparison=key, rule=rule, actual_net_OOD_successes=net,
            actual_net_positive_tasks=len(result['net_positive_tasks']), clean_difference_pp=clean['difference_pp'], passed=passed))
    training_jobs = read(BASE / 'training_jobs.json')
    for job_id in [training_jobs['GPU_smoke']] + [training_jobs['full'][mode]['GPU'] for mode in MODES]:
        job = account(job_id)
        assert job['state'] == 'COMPLETED' and job['exit_code'] == '0:0'
        costs.append(job)
    assert len(costs) == len({r['job_id'] for r in costs}) == 11
    for name, content in [('by_case.csv', rows), ('paired_cases.csv', pairs), ('success_rates.csv', rates),
                          ('paired_differences.csv', differences), ('inference_per_shard.csv', latency),
                          ('factorial_interaction.csv', interactions)]:
        write_csv(HERE / name, content)
    storage = read(ROOT / 'alignment/v6/storage.json')
    figures = Path(storage['assets_root']) / f'figures/v21_optical_background/CPU_{os.environ["SLURM_JOB_ID"]}'
    plot(figures, rates, rows, plan['cases'], plan['category_display_map'])
    result = dict(status='completed80_new_plus80_reused_exposed_development', CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'], evaluation_source_sha256=source['identity_sha256'],
        new_valid_trials=80, reused_valid_trials=80, training_seed=0, independent_task_init_groups=10,
        summary=rates, paired_differences=differences, descriptive_factorial_interactions=interactions,
        frozen_replication_priority_checks=priority, Memory_replication_priority=all(r['passed'] for r in priority),
        no_automatic_replication_or_extension=True, actual336_tensor_restore_per_shard=restores,
        new_model_cohort_GPU_accounting=costs, model_cohort_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs),
        cost_scope='One smoke job once + two full5000 + eight evaluation jobs; optional142 validation separately, old v16 not recharged',
        policy_failures=sum(not r['success'] for r in rows),
        new_policy_failures=sum(not r['success'] for r in rows if r['setting'] in ORDER[2:]),
        valid_infrastructure_errors=0, figures=str(figures), AI_image_review='pending actual inspection',
        human_reviews=0, online_external_teacher=False, formal_or_reserved=False, goal_achieved=False,
        metadata_sha256={r['metadata']: sha(r['metadata']) for r in rows},
        limits='One seed,40 exposed cases per setting/10 task-init groups; three-category LIBERO10/Long subset, '
            'not full LIBERO-Plus. Task intervals descriptive, not calibrated significance. Fixed5000 and all gains/losses retained. '
            'Pairing is initial state and RNG rules; later trajectories naturally diverge. No pooled latency from medians.')
    with (HERE / 'summary.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    lines = ['# v21：背景覆盖×Memory的固定开发对照', '', result['limits'], '',
             '| Setting | Clean | OOD | Light | Background | Sensor |', '|---|---:|---:|---:|---:|---:|']
    for setting, label in zip(ORDER, LABELS):
        cells = []
        for group in GROUPS:
            value = next(r for r in rates if r['setting'] == setting and r['group'] == group)
            cells.append(f"{value['successes']}/{value['trials']} ({100 * value['rate']:.1f}%)")
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '80新＋80旧实际起点、首输入与RNG/缓存/counter已审计；所有真实520失败保留。'
              '八个新评测作业均严格恢复336参数和原初始化/source；执行无额外教师、projector、增强或renderer神经输入。',
              '', '逐案例增损与描述性任务区间：', '', json.dumps(differences, ensure_ascii=False, indent=2),
              '', '冻结的Memory复核优先门槛：', '', json.dumps(priority, ensure_ascii=False, indent=2),
              '', '仅两项均通过才获得Memory多seed优先；通过也不等于可信显著收益或总体目标完成。'
              '数据覆盖贡献与对齐贡献分开报告，不自动续步数/加seed。', '',
              f"模型cohort GPU分配{result['model_cohort_GPU_seconds']}秒：smoke仅计一次，原v16不重计；142只读补测另账。",
              '', '当前方法保留原native动作expert＋video/action LoRA与八层residual readers，'
              '不是从头重训动作head或S-VAM/AGRA原论文的完整复现。C0此前见过libero_all；后训练仅LIBERO-10。'
              'v3final与140预留未运行。']
    with (HERE / 'report.md').open('x') as stream:
        stream.write('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ['metadata_sha256', 'actual336_tensor_restore_per_shard']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
