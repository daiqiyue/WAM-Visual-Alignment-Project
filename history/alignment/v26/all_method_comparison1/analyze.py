"""All cases from8 completed or9 CPU-admitted settings; no selection or new model execution."""
import csv
import argparse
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
    parser=argparse.ArgumentParser();parser.add_argument('--scope',choices=['completed8','all9'],required=True);args=parser.parse_args()
    plan = checked(EV / 'plan.json')
    completed(plan['CPU_preflight'])
    destination=EV/args.scope;destination.mkdir(exist_ok=False)
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    mapping = read(ROOT / plan['case_mapping'])['cases']
    assert len(mapping) == 40 and len({r['case_id'] for r in mapping}) == 40
    settings = plan['settings'][:8] if args.scope=='completed8' else plan['settings']
    assert len(settings) == (8 if args.scope=='completed8' else 9)
    lookup, metadata_hashes, state_hashes, input_hashes = {}, {}, {}, {}
    for spec in settings:
        summary = read(ROOT / spec['summary'])
        completed(summary['CPU_job'])
        if spec['name']=='covariance_memory':
            from v26.evaluation.revision2.common import admitted_model
            model=admitted_model()
            assert summary['training_plan_sha256']==plan['covariance_training_plan_sha256']
            assert summary['evaluation_source_sha256']==plan['covariance_evaluation_source_sha256']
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
            if spec['name']=='covariance_memory':assert row['checkpoint_sha256']==model['sha256']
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
    assert len(lookup) == 40*len(settings)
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
        row['all_settings_failed'] = row['successes_among_correlated_settings'] == 0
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
    for filename, values in [('case_matrix.csv', wide), ('all_records.csv', long),
                             ('rates.csv', rates), ('paired_with_aug.csv', pairs)]:
        write_csv(destination / filename, values)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    labels = [s['label'] for s in settings]
    for ax, (title, category) in zip(axes.flat, [('Clean', 'Clean'), ('Lighting', 'Light Conditions'),
                                              ('Background texture', 'Background Textures'), ('Sensor', 'Sensor Noise')]):
        part = sorted([r for r in wide if r['category'] == category], key=lambda r: r['task_index'])
        assert [r['task_index'] for r in part] == list(range(10))
        values = np.array([[r[n] for r in part] for n in names])
        ax.imshow(values, cmap=ListedColormap(['#db704f', '#68b59a']), vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(10), [str(i) for i in range(10)])
        ax.set_yticks(range(len(settings)), [f'{label} ({100*float(values[i].mean()):.0f}%)' for i, label in enumerate(labels)], fontsize=9)
        ax.set(xlabel='Task index', title=title)
        for i in range(len(settings)):
            for j in range(10):
                ax.text(j, i, '1' if values[i, j] else '0', ha='center', va='center', fontsize=9)
    fig.suptitle(f'Same40 exposed development cases,seed0 | 1 success /0 failure\n{len(settings)} correlated settings, not{40*len(settings)} independent trials',fontsize=12)
    for suffix in ['png', 'pdf']:
        fig.savefig(destination / f'case_matrix.{suffix}', dpi=170)
    plt.close(fig)
    shared = [r for r in wide if r['all_settings_failed']]
    result = dict(state='completed_CPU_synthesis_all40_matched_data_settings', scope=args.scope,
        CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.now(timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'], rows=40*len(settings), distinct_cases=40, settings=names,
        shared_failure_cases=[r['case_id'] for r in shared],
        metadata_sha256=metadata_hashes, initial_state_sha256=state_hashes,
        first_input_sha256=input_hashes, all_starts_inputs_and_seed_rules_paired=True,
        additional_training_updates=0, additional_rollouts=0, additional_GPU_jobs=0,
        formal_or_reserved=False, original_v3_v4_unchanged=True, goal_achieved=False,
        figure_AI_view='pending', human_reviews=0,
        limitations='Post-hoc descriptive synthesis of adaptive exposed development results, one training seed,10 task-init groups,three visual families of LIBERO10/Long. Policies correlated; no significance or universal failure claim. Other old-data Theia policies solved sensor029; strong DANN solves lighting027. No new outcome or repeated old evaluation.')
    with (destination / 'summary.json').open('x') as stream:
        json.dump(result, stream, indent=2)
    lines = [f'# 同数据、{len(settings)}个已完成设置的全案例汇总', '', result['limitations'], '',
        '| Setting | Clean | OOD | Lighting | Background | Sensor |', '|---|---:|---:|---:|---:|---:|']
    order = ['Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise']
    for spec in settings:
        cells = [next(r for r in rates if r['setting'] == spec['name'] and r['group'] == g) for g in order]
        lines.append('| ' + spec['label'] + ' | ' + ' | '.join(f"{r['successes']}/{r['trials']}" for r in cells) + ' |')
    lines += ['', '本表全部设置共同失败（不扩展到其他历史方法）：' + ', '.join(result['shared_failure_cases']),
        '', f'全部{40*len(settings)}条记录是已有40案例×{len(settings)}设置，不是新增rollout或独立示范。所有案例的物理起点、首输入和seed7重置规则逐一核对。执行后轨迹会分歧。',
        '衰减模型已完成完整负结果；Covariance仅在all9范围通过严格CPU终审后加入，completed8不预填。旧数据Theia的sensor029成功反例保留；lighting027不能称本表所有设置共同失败，因为强DANN已解决它。',
        '', '本表不自动挑checkpoint、调参或扩seed，沿用每个方法先前固定的比较规则。此汇总用于完整呈现已暴露开发证据，不证明某一种表征导致成败，也不是新的未见正式测试。',
        '', '图表生成不等于AI查看；实际图像审阅另存独立记录。']
    (destination / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
