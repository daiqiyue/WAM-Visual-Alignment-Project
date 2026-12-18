"""Audit80 partitioned new trials and unchanged80 references, never synthesize data."""
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case, paired, write_csv
from v16.evaluation.report import account
from v16.evaluation.common import selected_plan as old_plan
from .common import ROOT, BASE, HERE, MODES, selected_plan, source_gate, model_out, shard_out, read, sha
from .plots import ORDER, LABELS, GROUPS, plot_all


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = selected_plan(); _, schedule = source_gate(); target = HERE / 'summary.json'; assert not target.exists()
    jobs = read(HERE / 'jobs.json')['jobs']; rows = []; values = {}; costs = []; latency = []
    mapping = {r['case_id']: r for r in read(ROOT / 'alignment/v18/post_analysis_revision1/case_mapping.json')['cases']}
    for model in plan['models']:
        mode = model['mode']; out = model_out(mode); out.mkdir(parents=True, exist_ok=True)
        observed = set(); restores = []; medians = []; total_chunks = 0; peak_bytes = 0
        for shard in range(4):
            job = account(jobs[mode][str(shard)]['GPU']); assert job['state'] in ['COMPLETED', 'TIMEOUT']; costs.append(job)
            local = shard_out(mode, shard); status = read(local / 'status.json'); restore = read(local / 'checkpoint_restore_exact.json')
            assert status['completed_trials'] == status['planned_trials'] == len(status['results']) == 10
            assert status['status'] == 'completed' or job['state'] == 'TIMEOUT'
            assert {r['case_id'] for r in status['results']} == set(schedule['shards'][shard]['case_ids'])
            assert restore['passed'] and restore['tensors'] == 340 and restore['checkpoint_step'] == 5000
            assert restore['loss_only_head_removed_after_restore']; restores.append(dict(shard=shard, **restore))
            profile = status.get('neural_chunk_latency_seconds', {})
            if profile.get('median') is not None: medians.append(profile['median'])
            total_chunks += profile.get('count', 0)
            peak_bytes = max(peak_bytes, status.get('parent_policy_peak_allocated_bytes', 0))
            latency.append(dict(model=mode, training_seed=0, shard=shard, GPU_job=job['job_id'],
                                median_native_chunk_seconds=profile.get('median'), measured_chunks=profile.get('count'),
                                parent_policy_peak_allocated_bytes=status.get('parent_policy_peak_allocated_bytes'),
                                scope=profile.get('scope', 'unavailable'), online_external_teacher=False,
                                note='Per-shard median; never average medians into a pooled median'))
            for case in [c for c in plan['cases'] if c['case_id'] in schedule['shards'][shard]['case_ids']]:
                assert case['case_id'] not in observed; observed.add(case['case_id'])
                row, value = audit_case(plan, model, local, case)
                row.update(model=mode, training_seed=0, execution_shard=shard, source='new v18 fixed5000 exposed development, unchanged case/RNG contract, parallel scheduling')
                spec = mapping[case['case_id']]; row.update(perturbation_suffix=spec['perturbation_suffix'], benchmark_difficulty_level=spec['benchmark_difficulty_level'],
                                                           optical_family=spec['optical_family'], optical_severity=spec['optical_severity'])
                rows.append(row); values[mode, case['case_id']] = value
                # New aliases only; actual videos/actions remain once in shared shard assets.
                parent = out / case['suite']; parent.mkdir(exist_ok=True)
                alias = parent / case['case_id']; actual = (local / case['suite'] / case['case_id']).resolve()
                if alias.is_symlink(): assert alias.resolve() == actual
                else: assert not alias.exists(); alias.symlink_to(actual, target_is_directory=True)
        assert observed == {c['case_id'] for c in plan['cases']}
        merged = dict(status='completed', mode=mode, training_seed=0, checkpoint_step=5000, completed_trials=40,
                      valid_shards=4, shard_restore_checks=restores, pooled_native_chunk_median=None,
                      measured_chunks=total_chunks, actual_shard_median_range=[min(medians), max(medians)] if medians else None,
                      parent_policy_max_of_shard_peak_allocated_bytes=peak_bytes,
                      median_limit='Raw per-chunk timings were not stored by unchanged native policy; pooled median unavailable, not median-of-medians',
                      execution_source_sha256=schedule['identity_sha256'])
        aggregate = out / 'aggregate_status.json'
        if aggregate.exists(): assert read(aggregate) == merged
        else:
            with aggregate.open('x') as f: f.write(json.dumps(merged, indent=2) + '\n')
    previous = old_plan(); oldproof = read(ROOT / 'alignment/v16/evaluation/summary.json')
    assert previous['cases'] == plan['cases'] and oldproof['new_valid_trials'] == 80
    for name, expected in oldproof['metadata_sha256'].items(): assert sha(name) == expected, name
    for model in previous['models']:
        mode = model['mode']; out = ROOT / 'alignment/v16/outputs/native_eval5000_attempt0' / mode / 'seed0'
        status = read(out / 'status.json'); profile = status['neural_chunk_latency_seconds']
        latency.append(dict(model=mode, training_seed=0, shard='original_unsplit', GPU_job=status['job_id'],
                            median_native_chunk_seconds=profile['median'], measured_chunks=profile['count'],
                            parent_policy_peak_allocated_bytes=status['parent_policy_peak_allocated_bytes'], scope=profile['scope'],
                            online_external_teacher=False, note='Original single-job model median, unchanged'))
        for case in previous['cases']:
            row, value = audit_case(previous, model, out, case)
            row.update(model=mode, training_seed=0, execution_shard='original_unsplit', source='reused unchanged v16 seed0 after actual zero-teacher parity')
            spec = mapping[case['case_id']]; row.update(perturbation_suffix=spec['perturbation_suffix'], benchmark_difficulty_level=spec['benchmark_difficulty_level'],
                                                       optical_family=spec['optical_family'], optical_severity=spec['optical_severity'])
            rows.append(row); values[mode, case['case_id']] = value
    assert len(rows) == len(values) == 160
    comparisons = [('Theia_without_memory', ORDER[0], ORDER[2]), ('Theia_with_memory', ORDER[1], ORDER[3]),
                   ('Memory_without_Theia', ORDER[0], ORDER[1]), ('Memory_with_Theia', ORDER[2], ORDER[3])]
    pairs = []
    for label, A, B in comparisons:
        for case in plan['cases']:
            row = paired(values[A, case['case_id']], values[B, case['case_id']], case, A)
            row.update(comparison_factor=label, method=B, training_seed=0); pairs.append(row)
    def member(row, group): return row['suite'] == 'plus' if group == 'OOD' else row['category'] == plan['category_display_map'][group]
    rates = []; differences = []; rng = np.random.default_rng(schedule['task_bootstrap']['seed'])
    draws = rng.integers(0, 10, (schedule['task_bootstrap']['repeats'], 10))
    for mode in ORDER:
        for group in GROUPS:
            part = [r for r in rows if r['model'] == mode and member(r, group)]
            assert len(part) == (30 if group == 'OOD' else 10)
            n = sum(r['success'] for r in part)
            rates.append(dict(model=mode, training_seed=0, group=group, successes=n, trials=len(part), rate=n/len(part)))
    for label, A, B in comparisons:
        for group in GROUPS:
            part = [p for p in pairs if p['comparison_factor'] == label and member(p, group)]
            delta = np.array([sum(int(p['method_success'])-int(p['control_success']) for p in part if p['task_index'] == t) for t in range(10)])
            den = np.array([sum(p['task_index'] == t for p in part) for t in range(10)]); assert np.all(den > 0)
            samples = 100*delta[draws].sum(1)/den[draws].sum(1)
            differences.append(dict(comparison_factor=label, group=group, control=A, method=B, cases=len(part),
                                    difference_pp=100*delta.sum()/den.sum(), descriptive_task_percentile2p5_pp=float(np.percentile(samples, 2.5)),
                                    descriptive_task_percentile97p5_pp=float(np.percentile(samples, 97.5)),
                                    gains=[p['case_id'] for p in part if p['comparison'] == 'gain'], losses=[p['case_id'] for p in part if p['comparison'] == 'loss']))
    per_task = []
    for mode in ORDER:
        for task in range(10):
            part = [r for r in rows if r['model'] == mode and r['task_index'] == task]; assert len(part) == 4
            per_task.append(dict(model=mode, task_index=task, base_task_name=part[0]['base_task_name'],
                                 clean_successes=sum(r['success'] for r in part if r['suite'] == 'clean'), clean_cases=1,
                                 OOD_successes=sum(r['success'] for r in part if r['suite'] == 'plus'), OOD_cases=3,
                                 note='Each task/category one case; not a precise task success estimate'))
    trainjobs = read(BASE / 'training_jobs/after_preflight.json')['jobs']
    for mode in MODES:
        for key in ['smoke_GPU', 'full_GPU']: costs.append(account(trainjobs[mode][key]))
    assert len(costs) == len({r['job_id'] for r in costs}) == 12
    extra = []
    for path in ['teacher_CPU_admission.json', 'full_teacher_CPU_admission.json', 'calibration_CPU_admission.json']:
        proof = read(BASE / path); extra.append(dict(job_id=proof['GPU_job'], allocated_GPU_seconds=proof['allocated_GPU_seconds'], scope=path))
    extra.append(account(read(BASE / 'evaluation/deployment_check_summary.json')['GPU_job']))
    extra.append(account(read(HERE / 'render_probe_summary.json')['GPU_job']))
    assert len({r['job_id'] for r in costs+extra}) == 17
    failures = [r for r in rows if not r['success']]
    assert all(r['steps'] == 520 and r['termination_reason'] == '520_step_limit' for r in failures)
    common = [c['case_id'] for c in plan['cases'] if c['suite'] == 'plus' and all(not values[m, c['case_id']]['success'] for m in ORDER)]
    for name, data in [('by_case.csv', rows), ('paired_cases.csv', pairs), ('success_rates.csv', rates),
                       ('paired_differences.csv', differences), ('per_task_outcomes.csv', per_task), ('inference_per_shard.csv', latency)]:
        write_csv(HERE / name, data)
    figures = Path(read(ROOT / 'alignment/v6/storage.json')['assets_root']) / 'figures/v18_current_theia/completed_seed0_sharded' / ('CPU_' + os.environ['SLURM_JOB_ID'])
    plot_all(figures, rates, rows, plan['cases'], plan['category_display_map'])
    result = dict(status='completed80_new_plus80_reused_valid_seed0_factorial_rollouts', CPU_job=os.environ['SLURM_JOB_ID'],
                  checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), training_plan_sha256=plan['identity_sha256'],
                  evaluation_source_sha256=schedule['identity_sha256'], cases_sha256=plan['evaluation_cases_sha256'],
                  new_valid_trials=80, reused_valid_trials=80, training_seed=0, unique_case_specs=40, task_initialization_groups=10,
                  summary=rates, paired_differences=differences, all_four_comparison_starts_exact=True,
                  common_OOD_failure_case_ids=common, valid_policy_failures=len(failures), valid_table_infrastructure_errors=0,
                  model_GPU_accounting=costs, extra_GPU_accounting=extra,
                  total_new_v18_GPU_seconds=sum(r['allocated_GPU_seconds'] for r in costs+extra),
                  reused_v16_GPU_seconds_separate=oldproof['allocated_new_GPU_seconds'],
                  metadata_sha256={r['metadata']: sha(r['metadata']) for r in rows}, figures=str(figures),
                  figure_sha256={str(p): sha(p) for p in sorted(figures.iterdir())}, AI_visual_review='pending actual inspection', human_reviews=0,
                  formal_or_reserved=False, goal_achieved=False,
                  limits='Single seed, exposed40 cases/10 task-init groups, known augmentation families; not full LIBERO-Plus or unseen state/family proof. Extra projector participates in shared gradient clip. No single-loss causal or significance claim. Scheduling changed only; all original cases/RNG rules unchanged.')
    target.write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# v18：固定5000步的四设置开发比较', '', '| 设置 | Clean | OOD | Light | Background | Sensor |', '|---|---:|---:|---:|---:|---:|']
    for mode, label in zip(ORDER, LABELS):
        cells = []
        for group in GROUPS:
            r = next(r for r in rates if r['model'] == mode and r['group'] == group)
            cells.append(f'{r["successes"]}/{r["trials"]} ({100*r["rate"]:.1f}%)')
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', result['limits'], '', '发布C0见过libero_all；本轮后训练只用LIBERO-10。原action DiT和8个残差深度reader、LoRA结构保留。Theia目标仅为当前两相机patch，监督动作实际读取的H17当前位置；这是当前语义监督改编，不称完整AGRA或S-VAM复现。训练用预测头恢复后移除，执行不运行Theia。',
              '', '80新执行分8个10-case作业，另80旧参考未重跑；不是增加到八个seed。相同起点和随机规则配对，轨迹在执行后自然分歧。每任务／类别只有一个case，不能把1/1当稳定成功率。类别各10例，因此此处OOD micro与三类macro相同。',
              '', '| 对比 | 分组 | 差值pp | gains | losses |', '|---|---|---:|---|---|']
    for d in differences:
        lines.append(f'| {d["comparison_factor"]} | {d["group"]} | {d["difference_pp"]:+.2f} | {", ".join(d["gains"]) or "none"} | {", ".join(d["losses"]) or "none"} |')
    lines += ['', f'共同OOD失败：{", ".join(common) or "none"}。全部case／任务／Plus编号／扰动suffix／视频路径见by_case.csv；全部配对方向均保留。表内{len(failures)}次策略失败均真实520步上限。',
              '', '原生策略未新增计时包装，所以只报告各实际分片的延迟中位数，不以中位数平均冒充整体中位数。推理成本／显存见inference_per_shard.csv。',
              '', f'本轮v18已完成GPU时间合计{result["total_new_v18_GPU_seconds"]}秒；17个实际GPU作业各计一次，其中包含分组顺序初始化探针（无策略动作）。旧v16的{oldproof["allocated_new_GPU_seconds"]}秒单列。CPU分析不计GPU时间。',
              '', '固定5000，不根据新开发成绩挑checkpoint。v3 final保持原状、140预留未执行，不根据此脚本自动续训或宣称目标达成。',
              '', f'![Success rates]({figures}/success_rates.png)', '', f'![All cases]({figures}/all_case_outcomes.png)']
    (HERE / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['metadata_sha256', 'figure_sha256', 'summary', 'paired_differences']}, indent=2))


if __name__ == '__main__':
    main()
