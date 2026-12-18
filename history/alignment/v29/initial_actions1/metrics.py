"""Post-hoc CPU diagnostics of already executed first native action chunks."""
import argparse
import csv
import datetime
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'alignment/v29'
OUT = BASE / 'initial_actions1/evidence/results'
CSV = BASE / 'evaluation/evidence/by_case.csv'
SETTINGS = ['background_aug', 'uniform_memory', 'sampled_action_alignment']
FILES = ['metadata.json', 'actions.npy', 'initial_sim_state.npy', 'first_input.json',
         'reset.json', 'action_trace.jsonl']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_records():
    with CSV.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 120
    assert set(x['setting'] for x in rows) == set(SETTINGS)
    return rows


def prepare():
    assert not OUT.exists()
    rows = load_records()
    files = {str(CSV): sha(CSV), str(Path(__file__).resolve()): sha(Path(__file__).resolve())}
    for extra in ['phase1/scripts/run_diagnostic.py', 'alignment/scripts/evaluate_plus.py', 'alignment/v29/initial_actions1/evidence/source_plan.json', 'alignment/v27/analysis/initial_actions_revision2.py']:
        path = ROOT / extra
        files[str(path)] = sha(path)
    for row in rows:
        directory = Path(row['metadata']).parent
        for name in FILES:
            path = directory / name
            files[str(path)] = sha(path)
    plan = {
        'state': 'locked_before_action_metric_calculation',
        'created_UTC': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'role': 'Descriptive fixed-case diagnosis. Outer source/metric protocol locked before any v29 rollout; exact file binding after strict40 report, before metric calculation. Not a confirmatory test.',
        'cases': sorted({r['case_id'] for r in rows}), 'settings': SETTINGS,
        'first_chunk': 8, 'components': {'translation': [0, 3], 'rotation': [3, 6], 'gripper': [6, 7]},
        'metrics': ['component_RMS_simulator_applied_command_units', 'gripper_sign_disagreement_fraction'],
        'contrasts': [['background_aug','sampled_action_alignment'], ['uniform_memory','sampled_action_alignment'], ['background_aug','uniform_memory']],
        'within_policy': 'All30 clean-versus-OOD first-chunk pairs per setting, only with identical actual initial physics, proprio and instructions.',
        'source_files': files, 'new_GPU_jobs': 0, 'new_rollouts': 0, 'new_training_updates': 0,
        'success_rate_selection': False, 'formal_or_reserved': False,
        'short_prefix_rule': 'Use minimum(8, actual executed lengths of both cases), at least1; keep every case and report actual count; no retry or success selection',
        'limits': 'The initial chunk is predicted before replanning. If a rollout terminates before8 commands, use the common actually executed prefix; equal-weight case aggregates explicitly retain these rows. Later trajectories diverge. Different actions can both be valid; low differences do not prove better control. Component units differ; do not combine translation, rotation and gripper into one score.'}
    plan['identity_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    OUT.mkdir()
    write_json(OUT / 'plan.json', plan)
    print({'state': plan['state'], 'source_files': len(files), 'plan_sha256': plan['identity_sha256']})


def differences(a, b, components):
    count = min(8, len(a), len(b))
    assert count > 0
    a,b = a[:count],b[:count]
    result = {'paired_executed_commands':count,'requested_commands':8}
    for name, (begin, end) in components.items():
        result[name + '_RMS'] = float(np.sqrt(np.mean(np.square(a[:, begin:end] - b[:, begin:end]))))
    result['gripper_sign_disagreement_fraction'] = float(np.mean(np.sign(a[:, 6]) != np.sign(b[:, 6])))
    return result


def write_csv(path, rows):
    with path.open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    plan = json.loads((OUT / 'plan.json').read_text())
    identity = plan.pop('identity_sha256')
    assert hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == identity
    for path, expected in plan['source_files'].items():
        assert sha(Path(path)) == expected, path
    rows = load_records()
    table = {}
    for row in rows:
        directory = Path(row['metadata']).parent
        trace = json.loads((directory / 'action_trace.jsonl').read_text().splitlines()[0])
        assert (trace['chunk'], trace['counter_before'], trace['video_seed'], trace['action_seed']) == (0, 0, 7, 8)
        assert trace['shape'] == [8, 7]
        reset = json.loads((directory / 'reset.json').read_text())
        assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0
        actions = np.load(directory / 'actions.npy', allow_pickle=False)
        assert actions.ndim == 2 and actions.shape[0] >= 1 and actions.shape[1] == 7
        assert np.isfinite(actions).all()
        first = np.ascontiguousarray(actions[:8])
        assert np.isin(first[:, 6], [-1.0, 1.0]).all(), 'Existing renderer applies binary gripper conversion'
        assert len(trace['action_sha256']) == 64
        # Continuous raw gripper values are not saved; their chunk hash is unreconstructible.
        table[(row['setting'], row['case_id'])] = dict(row=row, actions=first,
            state=np.load(directory / 'initial_sim_state.npy', allow_pickle=False),
            observation=json.loads((directory / 'first_input.json').read_text()))
    pairs, drift = [], []
    for setting in SETTINGS:
        selected = {k[1]: x for k, x in table.items() if k[0] == setting}
        assert len(selected) == 40
        clean = {int(x['row']['task_index']): x for x in selected.values() if x['row']['suite'] == 'clean'}
        assert len(clean) == 10
        for case in sorted(selected):
            x = selected[case]
            if x['row']['suite'] == 'clean':
                continue
            y = clean[int(x['row']['task_index'])]
            assert np.array_equal(x['state'], y['state'])
            assert x['observation']['proprio_sha256'] == y['observation']['proprio_sha256']
            assert x['observation']['instruction'] == y['observation']['instruction']
            pairs.append(dict(setting=setting, case_id=case, task_index=int(x['row']['task_index']),
                category=x['row']['category'], clean_success=y['row']['success'], OOD_success=x['row']['success'],
                **differences(y['actions'], x['actions'], plan['components'])))
    for control, method in plan['contrasts']:
        for case in plan['cases']:
            a, b = table[(control, case)], table[(method, case)]
            assert np.array_equal(a['state'], b['state']) and a['observation'] == b['observation']
            drift.append(dict(control=control, method=method, case_id=case,
                category=a['row']['category'], task_index=int(a['row']['task_index']),
                control_success=a['row']['success'], method_success=b['row']['success'],
                **differences(a['actions'], b['actions'], plan['components'])))
    assert len(pairs) == 90 and len(drift) == 120
    aggregate = []
    fields = ['translation_RMS', 'rotation_RMS', 'gripper_RMS', 'gripper_sign_disagreement_fraction']
    for setting in SETTINGS:
        for category in ['ALL_OOD'] + sorted({x['category'] for x in pairs}):
            selected = [x for x in pairs if x['setting'] == setting and (category == 'ALL_OOD' or x['category'] == category)]
            aggregate.append(dict(setting=setting, category=category, paired_cases=len(selected),
                **{name + '_mean': statistics.mean(x[name] for x in selected) for name in fields},
                **{name + '_median': statistics.median(x[name] for x in selected) for name in fields}))
    write_csv(OUT / 'all90_clean_OOD_pairs.csv', pairs)
    write_csv(OUT / 'all120_between_policy_pairs.csv', drift)
    write_csv(OUT / 'all_domain_statistics.csv', aggregate)
    result = {'state': 'completed_CPU_existing_first_chunks_only', 'plan_sha256': identity,
        'completed_UTC': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'all120_applied_command_arrays_finite_and_gripper_binary': True,
        'raw_native_chunk_hash_reconstruction': 'unavailable_after_irreversible_existing_gripper_threshold_not_a_policy_bug', 'all120_reset_and_RNG_rules_verified': True,
        'identical_clean_OOD_start_pairs': 90, 'identical_cross_policy_starts_and_input_pairs': 120,
        'unique_task_physics_groups': 10, 'aggregation': aggregate,
        'requested_commands_per_pair': 8, 'minimum_available_commands_within_policy': min(r['paired_executed_commands'] for r in pairs),
        'short_prefix_pairs_within_policy': sum(r['paired_executed_commands'] < 8 for r in pairs),
        'short_prefix_pairs_between_policy': sum(r['paired_executed_commands'] < 8 for r in drift),
        'new_GPU_jobs': 0, 'new_rollouts': 0, 'new_training_updates': 0,
        'goal_achieved': False, 'limits': plan['limits']}
    write_json(OUT / 'summary.json', result)
    lines = ['# 已执行首块动作的CPU诊断', '',
             '全部120条保存的实际执行命令有限，夹爪均为原评测转换后的±1；counter/cache重置和video7/action8初始随机数规则通过。策略原始连续夹爪在保存前已阈值化，无法重建原始chunk完整字节哈希，本报告不声称它们哈希一致。三设置各30个clean/OOD配对的实际初始物理状态、proprio及指令一致；三个跨策略比较各40案例输入完全一致。后续轨迹不声称同状态。', '',
             '这是暴露开发集的描述性诊断。v29新rollout前锁定所有40案例、三设置、三个对比及分量指标，结果终审后绑定实际文件。90个clean/OOD配对仍只有10个任务物理起点组。平移、旋转和夹爪单位不同，不合成一个总分；低差异可以来自多种情况，不等于更好的动作。', '',
             '| Setting | Category | Pairs | Mean translation RMS | Mean rotation RMS | Mean gripper RMS | Mean gripper sign disagreement |',
             '|---|---|---:|---:|---:|---:|---:|']
    for r in aggregate:
        lines.append(f'| {r["setting"]} | {r["category"]} | {r["paired_cases"]} | {r["translation_RMS_mean"]:.6f} | {r["rotation_RMS_mean"]:.6f} | {r["gripper_RMS_mean"]:.6f} | {r["gripper_sign_disagreement_fraction_mean"]:.4f} |')
    lines += ['', '仅使用初始观察一次预测的前8个执行命令，若提前终止则用两案例实际执行长度的公共前缀，逐配对报告长度并保留所有案例；没有对后续不相同状态的动作直接配对，没有把未来动作送入策略或训练。所有逐案例值与不利结果均保留。无新GPU、策略运行、训练或正式测试。']
    (OUT / 'findings_zh.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'aggregation'}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    from .common import gate
    gate(require_result=True)
    prepare() if args.prepare else run()
