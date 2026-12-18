"""Read all task-goal objects from the verified background and clean replays."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import dist
from pathlib import Path


BASE = Path(__file__).resolve().parent
RESULT = BASE / 'all_goal_subjects_20261122.json'
MODELS = {'native': 'matched_native_10k', 'query_free': 'v184'}
IDENTITY = ('case_id', 'suite', 'category', 'task_index', 'init_state_id', 'policy_seed', 'protocol_sha256')


def hashed_json(path, expected=None):
    raw = path.read_bytes()
    actual = sha256(raw).hexdigest()
    assert expected is None or actual == expected, path
    return json.loads(raw), actual


def inspect(folder, expected_hash, scored):
    case, _ = hashed_json(folder / 'completed.json', expected_hash)
    assert case['exact_start'] and case['exact_termination']
    assert case['steps'] == scored['steps'] and case['success'] == scored['success']
    trace, trace_hash = hashed_json(folder / 'contact_trace.json', case['hash_sources']['contact_trace.json'])
    samples = trace['samples']
    assert len(samples) == case['steps'] + 1 and all(samples[-1][-1]) == case['success']
    recorded = scored['telemetry']
    assert trace['goals'] == recorded['goals'] and samples[0][-1] == recorded['initial_goals']
    assert samples[0][2] == recorded['initial_subject_xyz']

    events = {}
    for idx, name in enumerate(trace['subjects']):
        if not trace['movable'][idx]:
            continue
        start = samples[0][2][idx]
        moved = next((step for step, row in enumerate(samples) if dist(start, row[2][idx]) >= .02), None)
        assert moved == recorded['subjects'][name]['movement_over_2cm']
        active = [bool(close and contacts[idx] == 3) for close, contacts, _, _ in samples]
        sustained = next((step - 2 for step in range(3, len(samples))
                          if all(active[step - 2:step + 1])), None)
        events[name] = dict(first_moved_2cm=moved, sustained_closed_bilateral=sustained)

    moved = [(v['first_moved_2cm'], name) for name, v in events.items() if v['first_moved_2cm'] is not None]
    same_object = [name for name, v in events.items()
                   if v['first_moved_2cm'] is not None and v['sustained_closed_bilateral'] is not None]
    new_goal_ids = [i for i, initial in enumerate(samples[0][-1]) if not initial]
    achieved = [i for i in new_goal_ids if recorded['first_true'][i] is not None]
    return dict(success=case['success'], steps=case['steps'], events=events,
                first_moved_subject=min(moved)[1] if moved else None,
                moved_subjects=[name for _, name in sorted(moved)],
                moved_and_sustained_subjects=same_object,
                new_goal_count=len(new_goal_ids), new_goals_ever=len(achieved),
                new_goals_retained=sum(samples[-1][-1][i] for i in new_goal_ids),
                all_goals_ever_individually=all(t is not None for t in recorded['first_true']),
                trace=str(folder / 'contact_trace.json'), trace_sha256=trace_hash)


def describe(rows, model):
    outcome = Counter()
    for row in rows:
        old_first = row['clean_first']
        d = row['background'][model]
        outcome['cases'] += 1
        outcome['no_reference_object_motion'] += old_first not in d['moved_subjects']
        outcome['no_movable_goal_subject_motion'] += not d['moved_subjects']
        outcome['alternative_goal_subject_moved_only'] += bool(d['moved_subjects'] and old_first not in d['moved_subjects'])
        outcome['no_sustained_closed_bilateral_on_any_movable_goal_subject'] += not any(
            v['sustained_closed_bilateral'] is not None for v in d['events'].values())
        outcome['moved_and_sustained_same_object'] += bool(d['moved_and_sustained_subjects'])
        outcome['no_new_task_predicate'] += d['new_goals_ever'] == 0
        outcome['new_task_predicate_ever'] += d['new_goals_ever'] > 0
        outcome['new_task_predicate_lost'] += d['new_goals_ever'] > d['new_goals_retained']
        outcome['all_task_predicates_ever_individually'] += d['all_goals_ever_individually']
    return dict(outcome)


def main():
    original, original_hash = hashed_json(BASE / 'verified_mechanics.json')
    assert original['fixed_background_cases'] == 40 and original['old_direct_scores_reused']
    earlier = {row['case']: row for row in original['rows']}
    donor_path = BASE.parent / 'v119_wrist_change/paired_eval/20000/summary.json'
    anchor_path = BASE.parent / 'v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json'
    donor_archive, donor_hash = hashed_json(donor_path)
    anchor_archive, anchor_hash = hashed_json(anchor_path)
    assert donor_archive['step'] == 20000 and anchor_archive['complete_protocol']
    donor = {r['case_id']: r for r in donor_archive['rows'] if r['arm'] == 'change_weighted_wrist' and r['category'] == 'Background Textures'}
    anchor = {r['case_id']: r for r in anchor_archive['rows'] if r['category'] == 'Background Textures'}
    assert len(donor) == len(anchor) == len(earlier) == 40 and donor.keys() == anchor.keys() == earlier.keys()

    rows, clean_count = [], 0
    for part in range(2):
        path = BASE / f'part{part}'
        verified, _ = hashed_json(path / 'verified.json', original['source_sha256'][str(path / 'verified.json')])
        plan, _ = hashed_json(path / 'plan.json', original['source_sha256'][str(path / 'plan.json')])
        root = path / f"GPU_{verified['job']}"
        receipt, _ = hashed_json(root / 'completed.json', verified['receipt_sha256'])
        assert receipt['plan'] == plan['identity_sha256'] and receipt['replayed_archived_commands_only']
        assert verified['paired_clean'] == plan['paired_clean']
        assert receipt['new_scored_rollouts'] == receipt['training_updates'] == 0
        replay = {}
        for tag, expected in receipt['hashes'].items():
            arm, case = tag.split('/')
            replay[tag] = inspect(root / tag, expected, verified['results'][arm]['results'][case])
        clean_count += len(set(verified['paired_clean'].values())) * len(MODELS)
        for case, clean in verified['paired_clean'].items():
            old = earlier[case]
            assert old['clean'] == clean and all(anchor[case][key] == donor[case][key] for key in IDENTITY)
            clean_first = replay[f'native/{clean}']['first_moved_subject']
            assert clean_first == old['first_moved_object_in_clean_reference'] and clean_first is not None
            background = {name: replay[f'{arm}/{case}'] for arm, name in MODELS.items()}
            assert background['v184']['success'] == bool(anchor[case]['candidate'])
            assert background['matched_native_10k']['success'] == bool(anchor[case]['native'])
            rows.append(dict(case=case, clean=clean, task=old['task'], clean_first=clean_first,
                             v119_success=bool(donor[case]['success']), background=background,
                             clean_replay={name: replay[f'{arm}/{clean}'] for arm, name in MODELS.items()}))
    assert len(rows) == len({r['case'] for r in rows}) == 40 and clean_count == 40
    assert Counter(r['task'] for r in rows) == {i: 4 for i in range(10)}
    v184_fails = [r for r in rows if not r['background']['v184']['success']]
    common_fails = [r for r in v184_fails if not r['background']['matched_native_10k']['success']]
    both_parents_fail = [r for r in v184_fails if not r['v119_success']]
    groups = dict(v184_failures=describe(v184_fails, 'v184'),
                  joint_v184_v119_failures=describe(both_parents_fail, 'v184'),
                  v119_only_success=describe([r for r in v184_fails if r['v119_success']], 'v184'),
                  matched_native_common_failures={model: describe(common_fails, model) for model in MODELS.values()})
    output = dict(utc=datetime.now(timezone.utc).isoformat(), fixed_background_cases=40,
                  inspected_replays=120, new_updates=0, new_scored_rollouts=0,
                  sustained_definition='3 consecutive 20 Hz samples with commanded closure and both fingers in contact',
                  subjects='movable bodies appearing as goal subjects, not every object in the scene',
                  sources={str(p): h for p, h in ((BASE / 'verified_mechanics.json', original_hash),
                                                   (anchor_path, anchor_hash), (donor_path, donor_hash))},
                  groups=groups, rows=rows)
    with RESULT.open('x') as file:
        json.dump(output, file, indent=2)
        file.write('\n')
    print(json.dumps(groups, indent=2))


if __name__ == '__main__':
    main()
