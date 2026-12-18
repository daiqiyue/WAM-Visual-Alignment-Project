"""Every case from seven completed settings; no selection or new model execution."""
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from v25.common import ROOT, read, sha, checked
from v21.training_common import completed

HERE = Path(__file__).resolve().parent
EV = HERE / 'evidence'


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert os.environ.get('SLURM_JOB_ID')
    plan = checked(EV / 'plan.json')
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    mapping = read(ROOT / plan['case_mapping'])['cases']
    assert len(mapping) == 40 and len({r['case_id'] for r in mapping}) == 40
    settings = plan['settings']
    assert len(settings) == 7
    lookup, metadata_hashes, state_hashes, input_hashes = {}, {}, {}, {}
    for spec in settings:
        summary = read(ROOT / spec['summary'])
        completed(summary['CPU_job'])
        assert summary['valid_infrastructure_errors'] == 0
        assert not summary['formal_or_reserved']
        with (ROOT / spec['by_case']).open() as stream:
            rows = [r for r in csv.DictReader(stream) if r['setting'] == spec['source_setting']]
        assert len(rows) == 40
        assert {r['case_id'] for r in rows} == {r['case_id'] for r in mapping}
        assert len({r['checkpoint_sha256'] for r in rows}) == 1
        for row in rows:
            case = row['case_id']
            path = Path(row['metadata'])
            digest = sha(path)
            assert digest == summary['metadata_sha256'][str(path)]
            metadata_hashes[str(path)] = digest
            meta = read(path)
            assert meta['status'] == row['status'] == 'completed'
            assert meta['success'] == (row['success'] == 'True')
            assert meta['steps'] == int(row['steps'])
            assert meta['checkpoint_sha256'] == row['checkpoint_sha256']
            assert meta['reset_and_all_chunk_seeds_verified'] and not meta.get('exceptions', [])
            assert row['reset_cache_RNG_actions_verified'] == 'True'
            if not meta['success']:
                assert meta['steps'] == 520 and meta['termination_reason'] == '520_step_limit'
            directory = path.parent
            reset = read(directory / 'reset.json')
            assert reset['counter'] == reset['reference_cache_entries_after'] == 0
            assert reset['RNG_seed'] == 7
            state = np.load(directory / 'initial_sim_state.npy')
            inputs = read(directory / 'first_input.json')
            state_hashes[str(directory / 'initial_sim_state.npy')] = sha(directory / 'initial_sim_state.npy')
            input_hashes[str(directory / 'first_input.json')] = sha(directory / 'first_input.json')
            lookup[spec['name'], case] = dict(row=row, state=state, inputs=inputs)
    assert len(lookup) == 280
    names = [s['name'] for s in settings]
    wide, long, rates, pairs = [], [], [], []
    for case in mapping:
        cid = case['case_id']
        reference = lookup[names[0], cid]
        row = {k: case[k] for k in ['case_id', 'task_index', 'suite', 'category',
                                    'base_task_name', 'Plus_id', 'Plus_name']}
        for name in names:
            value = lookup[name, cid]
            observed = value['row']
            assert observed['task_index'] == str(case['task_index'])
            assert observed['suite'] == case['suite'] and observed['category'] == case['category']
            assert observed['base_task_name'] == case['base_task_name']
            assert str(observed['Plus_id'] or '') == str(case['Plus_id'] or '')
            assert observed['Plus_name'] == case['Plus_name']
            assert np.array_equal(reference['state'], value['state']), (name, cid, 'start')
            assert reference['inputs'] == value['inputs'], (name, cid, 'input')
            row[name] = int(observed['success'] == 'True')
            long.append(dict(case_id=cid, setting=name, task_index=case['task_index'],
                category=case['category'], success=bool(row[name]), steps=int(observed['steps']),
                checkpoint_sha256=observed['checkpoint_sha256'], metadata=observed['metadata'],
                video=observed['video'], initial_state_input_and_seed_rule_paired=True))
        row['successes_among_correlated_settings'] = sum(row[n] for n in names)
        row['all_seven_failed'] = row['successes_among_correlated_settings'] == 0
        wide.append(row)
    groups = [('Clean', lambda r: r['suite'] == 'clean'), ('OOD', lambda r: r['suite'] == 'plus')]
    groups += [(c, lambda r, category=c: r['category'] == category)
               for c in ['Light Conditions', 'Background Textures', 'Sensor Noise']]
    for group, include in groups:
        part = [r for r in wide if include(r)]
        assert len(part) == (30 if group == 'OOD' else 10)
        for name in names:
            count = sum(r[name] for r in part)
            rates.append(dict(group=group, setting=name, successes=count,
                              trials=len(part), rate=count / len(part)))
        for name in names[1:]:
            gains = [r['case_id'] for r in part if r[name] and not r[names[0]]]
            losses = [r['case_id'] for r in part if r[names[0]] and not r[name]]
            pairs.append(dict(group=group, method=name, control=names[0],
                gains=';'.join(gains), losses=';'.join(losses), net_successes=len(gains)-len(losses)))
    for filename, values in [('case_matrix.csv', wide), ('all280_records.csv', long),
                             ('rates.csv', rates), ('paired_with_aug.csv', pairs)]:
        write_csv(EV / filename, values)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    labels = [s['label'] for s in settings]
    for ax, (title, category) in zip(axes.flat, [('Clean', 'Clean'), ('Lighting', 'Light Conditions'),
                                              ('Background texture', 'Background Textures'), ('Sensor', 'Sensor Noise')]):
        part = sorted([r for r in wide if r['category'] == category], key=lambda r: r['task_index'])
        assert [r['task_index'] for r in part] == list(range(10))
        values = np.array([[r[n] for r in part] for n in names])
        ax.imshow(values, cmap=ListedColormap(['#db704f', '#68b59a']), vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(10), [str(i) for i in range(10)])
        ax.set_yticks(range(7), [f'{label} ({sum(values[i])}/10)' for i, label in enumerate(labels)], fontsize=9)
        ax.set(xlabel='Task index', title=title)
        for i in range(7):
            for j in range(10):
                ax.text(j, i, '1' if values[i, j] else '0', ha='center', va='center', fontsize=9)
    fig.suptitle('Same 40 exposed development cases, seed0 | 1 success / 0 failure\nSeven correlated policies, not 280 independent trials', fontsize=12)
    for suffix in ['png', 'pdf']:
        fig.savefig(EV / f'case_matrix.{suffix}', dpi=170)
    plt.close(fig)
    shared = [r for r in wide if r['all_seven_failed']]
    result = dict(state='completed_CPU_synthesis_all40_seven_matched_data_settings',
        CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.now(timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'], rows=280, distinct_cases=40, settings=names,
        shared_failure_cases=[r['case_id'] for r in shared],
        metadata_sha256=metadata_hashes, initial_state_sha256=state_hashes,
        first_input_sha256=input_hashes, all_starts_inputs_and_seed_rules_paired=True,
        additional_training_updates=0, additional_rollouts=0, additional_GPU_jobs=0,
        formal_or_reserved=False, original_v3_v4_unchanged=True, goal_achieved=False,
        figure_AI_view='pending', human_reviews=0,
        limitations='Post-hoc descriptive synthesis of adaptive exposed development results, one training seed,10 task-init groups,three visual families of LIBERO10/Long. Policies correlated; no significance or universal failure claim. Other old-data Theia policies solved sensor029; strong DANN solves lighting027. No new outcome or repeated old evaluation.')
    with (EV / 'summary.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    lines = ['# 同数据、七个已完成设置的全案例汇总', '', result['limitations'], '',
        '| Setting | Clean | OOD | Lighting | Background | Sensor |', '|---|---:|---:|---:|---:|---:|']
    order = ['Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise']
    for spec in settings:
        cells = [next(r for r in rates if r['setting'] == spec['name'] and r['group'] == g) for g in order]
        lines.append('| ' + spec['label'] + ' | ' + ' | '.join(f"{r['successes']}/{r['trials']}" for r in cells) + ' |')
    lines += ['', '七个设置共同失败（仅指本表，不是所有历史方法）：' + ', '.join(result['shared_failure_cases']),
        '', '全部280条记录是已有40案例×7策略，不是新增rollout，也不是280个独立示范或统计样本。所有案例的物理起点、首输入和seed7重置规则逐一核对。动作执行后轨迹会分歧。',
        '新衰减模型尚未完成，故不纳入该表；不能给它预填成功率。旧数据Theia的sensor029成功反例仍保留；旧lighting027共同失败陈述不能扩展到完成后的DANN0.3。',
        '', '下一步仍按已经锁定的衰减单因素实验完成，不根据这个矩阵新增调参。无证据支持把固定DANN强度扩成三seed。此汇总用于约束共同失败的表述，不证明任何一种表征导致失败。',
        '', '图表生成不等于AI查看；实际图像审阅另存独立记录。']
    (EV / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
