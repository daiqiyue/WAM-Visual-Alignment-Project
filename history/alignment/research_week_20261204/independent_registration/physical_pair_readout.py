"""Describe visual robustness on the frozen physical pairs after full scoring."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
VISUAL = ('Background Textures', 'Camera Viewpoints', 'Light Conditions', 'Sensor Noise')
PHYSICS = ('post_warmup_simulator_state_sha256', 'proprio_sha256', 'instruction', 'robot')


def visual_pairs(records):
    clean = {row['cell'].split('|', 1)[0]: case for case, row in records.items() if row['case']['category'] == 'Clean'}
    assert len(clean) == 20
    pairs = {}
    counts = Counter()
    for case, row in records.items():
        category = row['case']['category']
        if category not in VISUAL:
            continue
        anchor_id = clean[row['cell'].split('|', 1)[0]]
        anchor = records[anchor_id]
        assert all(row['case'][field] == anchor['case'][field]
                   for field in ('task_index', 'init_state_id', 'seed', 'raw_float64_sha256'))
        assert all(row['witness'][field] == anchor['witness'][field] for field in PHYSICS)
        assert any(row['witness'][field] != anchor['witness'][field] for field in ('image_sha256', 'wrist_sha256'))
        assert not row['witness']['goal_before_policy'] and not anchor['witness']['goal_before_policy']
        pairs[case] = anchor_id
        counts[anchor_id, category] += 1
    assert counts == dict.fromkeys(((case, axis) for case in clean.values() for axis in VISUAL), 1)
    return pairs


def outcome(rows, arms):
    deltas = Counter(row['registered'] - row['router'] for row in rows)
    route_deltas = Counter(row['router'] - row['native'] for row in rows)
    return dict(trials=len(rows), successes={arm: sum(row[arm] for row in rows) for arm in arms},
                registered_wins=deltas[1], registered_losses=deltas[-1],
                router_wins_vs_native=route_deltas[1], router_losses_vs_native=route_deltas[-1])


def summarize(lock, identity, result, order=None):
    pairs = visual_pairs(lock['records'])
    arms = lock['arms']
    orders = list(lock['checkpoints']) if order is None else [str(order)]
    assert set(orders) <= set(lock['checkpoints'])
    assert result['lock'] == identity and result['conditions'] == arms and result['plus_training_inputs'] == 0
    assert result['scored_rollouts'] == len(orders)*len(lock['records'])*len(arms)
    assert set(result['per_order']) == set(orders)
    by_id = {(row['order'], row['case']): row for row in result['rows']}
    assert len(by_id) == len(result['rows'])
    assert set(by_id) == {(int(o), case) for o in orders for case in lock['records']}
    rows = []
    for (order, case), row in by_id.items():
        if case not in pairs:
            continue
        anchor_id = pairs[case]
        anchor = by_id[order, anchor_id]
        assert (row['category'], anchor['category']) == (lock['records'][case]['case']['category'], 'Clean')
        assert all(row['observation'][field] == anchor['observation'][field] for field in PHYSICS)
        assert all(type(row[arm]) is int and row[arm] in (0, 1) for arm in arms)
        assert row['applied'] or row['registered'] == row['router']
        rows.append(dict(row, anchor=anchor_id, common_clean_success=all(anchor[arm] == 1 for arm in arms),
                         native_router_clean_success=anchor['native'] == anchor['router'] == 1,
                         route_changed=row['route'] != anchor['route']))
    groups = {'combined': rows}
    groups.update({axis: [row for row in rows if row['category'] == axis] for axis in VISUAL})
    groups.update({f'order_{o}': [row for row in rows if row['order'] == int(o)] for o in orders})
    summary = {}
    for group, trials in groups.items():
        clean_passed = [row for row in trials if row['common_clean_success']]
        native_router_passed = [row for row in trials if row['native_router_clean_success']]
        applied = [row for row in trials if row['applied']]
        switched = [row for row in trials if row['route_changed']]
        summary[group] = dict(all_visual=outcome(trials, arms), common_clean=outcome(clean_passed, arms),
                              native_and_router_clean=outcome(native_router_passed, arms),
                              registration_applied=outcome(applied, arms), route_changed=outcome(switched, arms))
    return dict(execution=identity, axes=list(VISUAL), physical_visual_pairs=len(pairs),
                clean_anchors=len(set(pairs.values())), groups=summary,
                orders=[int(o) for o in orders], repeated_orders=len(orders), plus_training_inputs=0)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--order', type=int, choices=range(3), help='Read one fully scored order.')
    args = parser.parse_args()
    source = (HERE / 'execution.json').read_bytes()
    lock = json.loads(source)
    identity = sha256(source).hexdigest()
    pairs = visual_pairs(lock['records'])
    print(f'{len(pairs)} visual cases match {len(set(pairs.values()))} clean physical starts')
    if args.audit_only:
        return
    if args.order is None:
        payload = (HERE / 'results_all_orders' / 'verified.json').read_bytes()
        summary = summarize(lock, identity, json.loads(payload))
        summary['verified_report_sha256'] = sha256(payload).hexdigest()
        target = HERE / 'physical_pair_readout.json'
    else:
        from .report import recorded

        checked_identity, rows = recorded([args.order])
        checked = dict(lock=checked_identity, conditions=lock['arms'], plus_training_inputs=lock['plus_training_inputs'],
                       scored_rollouts=len(rows)*len(lock['arms']), per_order={str(args.order): {}}, rows=rows)
        summary = summarize(lock, identity, checked, order=args.order)
        summary['verified_rollout_count'] = checked['scored_rollouts']
        target = HERE / f'physical_pair_readout_order{args.order}.json'
    with target.open('x') as handle:
        json.dump(summary, handle, indent=2)
        handle.write('\n')
    print(summary['groups']['combined'])


if __name__ == '__main__':
    main()
