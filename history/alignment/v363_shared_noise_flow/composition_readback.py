"""Audit paired executed commands and outcomes from existing composition rollouts."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np

from v33.common import now, sha

from .development import ARMS, OUT, REGISTRY, history, read


def completed(plan, recorded_jobs):
    directory = OUT / plan['arm']
    budget = read(directory / 'budget.json')
    completed_cases = {}
    for entry in budget['history']:
        if 'finished_ns' not in entry or entry['job'] not in recorded_jobs:
            continue
        case = entry['key']
        assert case in plan['cases']
        suite = 'clean' if case.startswith('clean_') else 'plus'
        artifact = directory / 'private_rollouts' / 'rollouts' / suite / case
        path = artifact / 'metadata.json'
        if not path.is_file():
            continue
        result = read(path)
        if result['status'] != 'completed':
            continue
        assert result['case_id'] == case and case not in completed_cases
        assert result['GPU_job'] == entry['job']
        assert result['eval_plan_sha256'] == plan['identity_sha256']
        assert result['protocol_sha256'] == plan['protocol']
        assert result['checkpoint_sha256'] == plan['recipe']['anchor']
        assert result['arm'] == plan['arm'] and result['suite'] == suite
        assert result['reset_and_all_chunk_seeds_verified'] and not result['exceptions']
        termination = result['termination_reason']
        assert 0 < result['steps'] <= 520
        if result['success']:
            assert termination == 'simulator_success'
        elif termination == '520_step_limit':
            assert result['steps'] == 520
        else:
            assert termination == 'simulator_done'
        assert read(artifact / 'flow_recipe.json') == dict(identity=plan['recipe_sha256'], **plan['recipe'])
        start = read(artifact / 'canonical_start_guard.json')
        assert start['passed']
        with (artifact / 'action_trace.jsonl').open() as handle:
            first = json.loads(handle.readline())
        assert first['chunk'] == first['counter_before'] == 0 and first['all_finite']
        action_path = artifact / 'actions.npy'
        actions = np.load(action_path, allow_pickle=False)
        assert actions.shape == (result['steps'], 7) and len(actions) >= 8 and np.isfinite(actions).all()
        timing = read(artifact / 'policy_timing.json')
        assert not timing['online_teacher'] and len(timing['seconds']) == (len(actions) + 7) // 8
        completed_cases[case] = dict(metadata=result, metadata_sha256=sha(path),
                                     actions_sha256=sha(action_path), first_actions=actions[:8],
                                     first_trace=first, start=start['actual'],
                                     median_planning_seconds=median(timing['seconds']))
    return completed_cases


def compare(require_complete):
    registry = read(REGISTRY)
    dispatch = read(OUT / 'dispatch.json')
    assert registry['identity_sha256'] == dispatch['registry']
    plans = {arm: read(registry['arms'][arm]['path']) for arm in ARMS}
    cases = plans[ARMS[0]]['cases']
    assert len(cases) == len(set(cases)) == 140
    for arm, plan in plans.items():
        assert plan['identity_sha256'] == registry['arms'][arm]['identity_sha256']
        assert plan['cases'] == cases and plan['protocol'] == registry['protocol']
    series = {arm: completed(plan, set(dispatch['arms'][arm]['jobs'].values())) for arm, plan in plans.items()}
    past = {name: {r['case_id']: r for r in rows} for name, rows in history().items()}
    assert all(set(rows) == set(cases) for rows in past.values())
    if require_complete:
        assert dispatch['status'] == 'all_arms_independently_verified'
        verified = read(OUT / 'paired.json')
        assert verified['registry'] == registry['identity_sha256']
        for arm, values in series.items():
            audited = verified['rows'][arm]
            assert len(audited) == len(values) == len(cases)
            for row in audited:
                record = values[row['case_id']]
                assert record['metadata_sha256'] == row['metadata_sha256']
                assert record['actions_sha256'] == row['executed_action_array_sha256']
                assert record['metadata']['success'] == row['success']

    groups = {}
    rows = []
    for case in cases:
        if not all(case in series[arm] for arm in ARMS):
            continue
        a, b = (series[arm][case] for arm in ARMS)
        assert a['start'] == b['start']
        for key in ('video_seed', 'action_seed'):
            assert a['first_trace'][key] == b['first_trace'][key]
        reference = past['v184'][case]
        category = reference['category']
        for value in (a, b):
            for key in ('suite', 'category', 'task_index', 'init_state_id', 'protocol_sha256'):
                assert value['metadata'][key] == reference[key]
            assert value['first_trace']['video_seed'] == reference['policy_seed']
        delta = a['first_actions'].astype(np.float64) - b['first_actions']
        outcomes = {arm: int(series[arm][case]['metadata']['success']) for arm in ARMS}
        outcomes.update({name: int(reference_rows[case]['success']) for name, reference_rows in past.items()})
        comparison = dict(case_id=case, task_index=reference['task_index'], category=category, success=outcomes,
                          translation_mae_first_eight=float(np.abs(delta[:, :3]).mean()),
                          rotation_mae_first_eight=float(np.abs(delta[:, 3:6]).mean()),
                          gripper_disagree_steps=int(np.count_nonzero(delta[:, 6])),
                          metadata_sha256={arm: series[arm][case]['metadata_sha256'] for arm in ARMS},
                          actions_sha256={arm: series[arm][case]['actions_sha256'] for arm in ARMS},
                          steps={arm: series[arm][case]['metadata']['steps'] for arm in ARMS},
                          median_planning_seconds={arm: series[arm][case]['median_planning_seconds'] for arm in ARMS})
        rows.append(comparison)
        groups.setdefault(category, []).append(comparison)
        if reference['suite'] == 'plus':
            groups.setdefault('OOD', []).append(comparison)

    summaries = {}
    for category, group in groups.items():
        joint = Counter((r['success'][ARMS[0]], r['success'][ARMS[1]]) for r in group)
        by_parent_outcome = {}
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            stratum = [r for r in group if (r['success']['v184'], r['success']['v119']) == (a, b)]
            by_parent_outcome[f'v184_{a}_v119_{b}'] = dict(cases=len(stratum), successes={
                arm: sum(r['success'][arm] for r in stratum) for arm in ARMS})
        summaries[category] = dict(cases=len(group), successes={name: sum(r['success'][name] for r in group)
                                                               for name in (*ARMS, *past)},
                                   flow_only=joint[1, 0], average_only=joint[0, 1],
                                   by_parent_outcome=by_parent_outcome,
                                   distinct_first_command_blocks=sum(bool(r['translation_mae_first_eight'] or
                                       r['rotation_mae_first_eight'] or r['gripper_disagree_steps']) for r in group),
                                   median_planning_seconds_by_arm={arm: median(r['median_planning_seconds'][arm]
                                                                                for r in group) for arm in ARMS})

    return dict(utc=now(), registry=registry['identity_sha256'], common_completed_cases=len(rows),
                complete_fixed_development_protocol=len(rows) == len(cases),
                per_arm_completed={arm: len(values) for arm, values in series.items()},
                initial_commands_only=True, latency_not_hardware_matched=True, summaries=summaries, rows=rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    snapshot = compare(args.require_complete)
    with args.output.open('x') as file:
        json.dump(snapshot, file, indent=2)
        file.write('\n')
    print({k: snapshot[k] for k in ('common_completed_cases', 'per_arm_completed', 'summaries')})
