"""Read fixed regional rollouts with their matched native and anchor references."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from v166_clean_object_motion_readout.probe import slurm_done
from v331_current_spatial_edges import evaluate


ROOT = Path(__file__).resolve().parent
TARGET = 'target_neighborhood'
SHIFTED = 'displaced_neighborhood'
NATIVE = 'matched_native'
ANCHOR = 'v184'
ARMS = TARGET, SHIFTED, NATIVE, ANCHOR
IDENTITY = ('case_id', 'task_index', 'category', 'suite', 'init_state_id', 'policy_seed', 'protocol_sha256')


def load(path):
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def verify_execution(row, meta_path):
    directory = meta_path.parent
    guard, _ = load(directory / 'canonical_start_guard.json')
    reset, _ = load(directory / 'reset.json')
    assert guard['passed'] and 'post_warmup_simulator_state_sha256' in guard['actual']
    assert reset['counter'] == reset['action_chunk_index'] == reset['reference_cache_entries_after'] == 0
    assert reset['RNG_seed'] == row['policy_seed']
    raw = (directory / 'actions.npy').read_bytes()
    actions = np.load(directory / 'actions.npy', allow_pickle=False)
    assert actions.shape == (row['steps'], 7) and len(actions) >= 8 and np.isfinite(actions).all()
    with (directory / 'action_trace.jsonl').open() as source:
        first = json.loads(source.readline())
    assert first['chunk'] == first['counter_before'] == 0 and first['all_finite']
    assert (first['video_seed'], first['action_seed']) == (row['policy_seed'], row['policy_seed'] + 1)
    physical = actions[:8].copy()
    assert np.isin(physical[:, 6], (-1, 1)).all()
    policy = physical.copy()
    policy[:, 6] = policy[:, 6] < 0
    assert sha256(policy.tobytes()).hexdigest() == first['action_sha256']
    return guard['actual'], physical, sha256(raw).hexdigest()


def candidate(name, sources, complete):
    arm_root = ROOT / name / 'development'
    registry_path, dispatch_path = arm_root / 'registry.json', arm_root / 'dispatch.json'
    registry, sources[str(registry_path)] = load(registry_path)
    dispatch, sources[str(dispatch_path)] = load(dispatch_path)
    assert registry['identity_sha256'] == dispatch['registry'] and registry['direct_policy']
    assert registry['original_clean_only']
    expected = registry['arms'][evaluate.ARM]
    plan_path = Path(expected['path'])
    plan, sources[str(plan_path)] = load(plan_path)
    assert plan['identity_sha256'] == expected['identity_sha256'] and plan['plus_not_used_for_fit']
    assert plan['protocol'] == registry['protocol'] and plan['shared_writes'] == 0
    assert len(plan['cases']) == len(set(plan['cases'])) == 140
    folder = plan_path.parent
    journal, _ = load(folder / 'budget.json')
    finished = {r['key']: str(r['job']) for r in journal['history'] if 'finished_ns' in r}
    valid = dispatch['arms'][evaluate.ARM]['jobs']
    output = {}
    for index, case in enumerate(plan['cases']):
        job = valid.get(str(index // 20))
        if not job or finished.get(case) != str(job):
            continue
        suite = 'clean' if case.startswith('clean_') else 'plus'
        p = folder / 'private_rollouts' / 'rollouts' / suite / case / 'metadata.json'
        row, mh = load(p)
        if row['status'] != 'completed':
            continue
        if suite == 'clean':
            row['policy_seed'] = row['initialization_seed']
        assert str(row['GPU_job']) == str(job) and row['case_id'] == case and row['suite'] == suite
        assert row['protocol_sha256'] == plan['protocol'] and row['eval_plan_sha256'] == plan['identity_sha256']
        assert row['checkpoint_sha256'] == plan['point']['receipt']['sha256'] and row['checkpoint_step'] == 15000
        assert row['reset_and_all_chunk_seeds_verified'] and not row['exceptions']
        assert row['success'] == (row['termination_reason'] == 'simulator_success')
        assert 0 < row['steps'] <= 520
        if row['termination_reason'] == '520_step_limit':
            assert row['steps'] == 520
        start, first, ah = verify_execution(row, p)
        output[case] = dict(row=row, metadata_sha256=mh, action_sha256=ah, start=start, first=first)

    if complete:
        assert len(output) == 140
        for shard in range(7):
            path = folder / f'verified_shard{shard}.json'
            proof, sources[str(path)] = load(path)
            assert proof['eval_plan_sha256'] == plan['identity_sha256']
            slurm_done(proof['job'])
            assert [r['case_id'] for r in proof['rows']] == plan['cases'][20*shard:20*(shard+1)]
            for row in proof['rows']:
                scanned = output[row['case_id']]
                assert row['metadata_sha256'] == scanned['metadata_sha256']
                assert row['executed_action_array_sha256'] == scanned['action_sha256']
    return plan, registry, output


def references(plan, native_checkpoint, sources):
    anchor, sources[str(evaluate.ANCHOR)] = load(evaluate.ANCHOR)
    assert anchor['complete_protocol'] and anchor['protocol'] == plan['protocol']
    assert [r['case_id'] for r in anchor['rows']] == plan['cases']
    native = []
    for shard in range(7):
        path = evaluate.MATCHED / f'verified_shard{shard}.json'
        result, sources[str(path)] = load(path)
        assert [r['case_id'] for r in result['rows']] == plan['cases'][20*shard:20*(shard+1)]
        assert all(r['checkpoint_sha256'] == native_checkpoint for r in result['rows'])
        native.extend(result['rows'])
    return {
        NATIVE: {r['case_id']: r for r in native},
        ANCHOR: {r['case_id']: dict(r, success=r['candidate']) for r in anchor['rows']},
    }


def outcome_block(group):
    pairs = {}
    for arm in (SHIFTED, NATIVE, ANCHOR):
        pairs[arm] = dict(
            target_only=sum(r['success'][TARGET] > r['success'][arm] for r in group),
            reference_only=sum(r['success'][TARGET] < r['success'][arm] for r in group),
        )
    return dict(cases=len(group), successes={arm: sum(r['success'][arm] for r in group) for arm in ARMS},
                target_contrasts=pairs)


def compare(complete):
    sources = {str(Path(__file__)): sha256(Path(__file__).read_bytes()).hexdigest()}
    p, registry, left = candidate(TARGET, sources, complete)
    q, reference_registry, right = candidate(SHIFTED, sources, complete)
    assert (p['cases'], p['protocol']) == (q['cases'], q['protocol'])
    assert registry['matched_checkpoint'] == reference_registry['matched_checkpoint']
    baselines = references(p, registry['matched_checkpoint'], sources)
    cohorts, by_task, rows = defaultdict(list), defaultdict(list), []
    for case in p['cases']:
        if case not in left or case not in right:
            continue
        a, b = left[case], right[case]
        c, d = baselines[NATIVE][case], baselines[ANCHOR][case]
        assert a['start'] == b['start']
        reports = a['row'], b['row'], c, d
        assert all(len({r[k] for r in reports}) == 1 for k in IDENTITY)
        diff = a['first'].astype(np.float64) - b['first']
        row = dict(case_id=case, task_index=c['task_index'], category=c['category'],
                   success={arm: int(report['success']) for arm, report in zip(ARMS, reports, strict=True)},
                   regional_steps={TARGET: a['row']['steps'], SHIFTED: b['row']['steps']},
                   metadata_sha256={TARGET: a['metadata_sha256'], SHIFTED: b['metadata_sha256']},
                   executed_actions_sha256={TARGET: a['action_sha256'], SHIFTED: b['action_sha256']},
                   first_eight_translation_rms=float(np.sqrt((diff[:, :3]**2).mean())),
                   first_eight_rotation_rms=float(np.sqrt((diff[:, 3:6]**2).mean())),
                   first_eight_gripper_differences=int(np.count_nonzero(diff[:, 6])))
        rows.append(row)
        cohorts[c['category']].append(row)
        if c['suite'] == 'plus':
            cohorts['OOD'].append(row)
            by_task[c['task_index']].append(row)
    if complete:
        assert {name: len(group) for name, group in cohorts.items()} == evaluate.BY_CATEGORY
    return dict(utc=datetime.now(timezone.utc).isoformat(), fixed_development_only=True,
                scope='first executed action block and completed episode outcomes',
                complete_fixed_manifest=len(rows) == 140, independently_verified_complete=complete,
                per_candidate_completed={TARGET: len(left), SHIFTED: len(right)},
                by_category={name: outcome_block(group) for name, group in cohorts.items()},
                by_plus_task={name: outcome_block(group) for name, group in by_task.items()},
                rows=rows, sources=sources)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    result = compare(args.require_complete)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(result['per_candidate_completed'], result['by_category'], flush=True)
