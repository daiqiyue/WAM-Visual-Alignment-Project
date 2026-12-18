"""Locate the shared donor prefix and measure how outcomes vary after it."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ORDERS = ('0', '1', '2')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def first_difference(a, b):
    overlap = min(len(a), len(b))
    different = np.flatnonzero(np.any(a[:overlap] != b[:overlap], axis=1))
    return int(different[0]) if len(different) else None


def main():
    result_dir = HERE / 'order_replication_results'
    table = result_dir / 'paired.csv'
    summary = result_dir / 'verified.json'
    lock = HERE / 'residual_placement_geometry_lock.json'
    geometry = HERE / 'residual_placement_CPU_7598559/verified.json'
    assert read(summary)['csv_sha256'] == digest(table) and read(geometry)['plan'] == digest(lock)
    selected = read(lock)
    cases = selected['failed_to_anchor']
    actions_by_case = defaultdict(dict)
    with table.open(newline='') as source:
        for row in csv.DictReader(source):
            if row['case'] in cases:
                assert row['order'] not in actions_by_case[row['case']]
                actions_by_case[row['case']][row['order']] = row
    assert set(actions_by_case) == set(cases)
    replays = HERE / 'residual_failures_CPU_7598284'
    subjects = {r['case']: r['outputs']['0']['router']['subjects']
                for r in (read(path) for path in replays.glob('shard_*/*.json'))}
    geometry_cases = defaultdict(list)
    for entry in read(geometry)['paired_placements']:
        geometry_cases[entry['case']].append(entry)
    sources = {path: digest(path) for path in (table, summary, lock, geometry)}
    bank_by_task = {}
    results = []
    for cid, by_order in sorted(actions_by_case.items()):
        assert set(by_order) == set(ORDERS)
        first = by_order['0']
        if any(r['actor'] != 'retrieval' for r in by_order.values()):
            continue
        commands, observations = {}, []
        for order, row in by_order.items():
            verified = Path(row['router_receipt'])
            actions = verified.with_name('actions.npy')
            actor = read(verified)
            assert actor['success'] == bool(int(row['router'])) and actor['case'] == cid
            assert digest(actions) == actor['assets']['actions.npy']
            commands[order] = np.load(actions, allow_pickle=False)
            assert commands[order].shape == (actor['steps'], 7)
            observations.append(actor['first'])
            sources.update({verified: digest(verified), actions: digest(actions)})
        assert all(obs == observations[0] for obs in observations)
        difference = {i + '-' + j: first_difference(commands[i], commands[j]) for i, j in combinations(ORDERS, 2)}
        task = selected['clean_index'][first['task']]
        if task not in bank_by_task:
            label, = [Path(path) for path in selected['sources']
                      if Path(path).name == 'verified.json' and Path(path).parent.name == f'task_{task}']
            bank = label.with_name('library.npz')
            meta = read(label)
            assert digest(label) == selected['sources'][str(label)] and digest(bank) == meta['bank']
            sources.update({label: digest(label), bank: meta['bank']})
            with np.load(bank, allow_pickle=False) as data:
                bank_by_task[task] = {episode: data[f'e{episode}_cmd'][:, 6] for episode in meta['train_ids']}
        boundary = difference['0-1']
        compatible = [episode for episode, grip in bank_by_task[task].items()
                      if len(grip) == boundary and np.array_equal(commands['0'][:boundary, 6], grip)]
        same_boundary = boundary is not None and boundary > 0 and len(set(difference.values())) == 1
        supported = same_boundary and bool(compatible)
        xy_failed = [entry['ood']['goal'] for entry in geometry_cases[cid]
                     if entry['stage'] == 'held_object_did_not_enter_xy_region']
        starts = [dict(goal=goal, first_contact=subjects[cid].get(goal[1], {}).get('sustained_bilateral_closed_step'))
                  for goal in xy_failed]
        results.append(dict(case=cid, category=first['category'], first_difference=difference,
                            compatible_clean_donors=compatible, supported_donor_boundary=boundary if supported else None,
                            order_success={order: int(row['router']) for order, row in by_order.items()},
                            xy_failed_contact_starts=starts))
    supported = [row for row in results if row['supported_donor_boundary'] is not None]
    phases = Counter()
    for row in supported:
        for goal in row['xy_failed_contact_starts']:
            first = goal['first_contact']
            phase = 'unknown' if first is None else ('before_boundary' if first < row['supported_donor_boundary'] else 'at_or_after_boundary')
            phases[phase] += 1
    report = dict(sources={str(path): value for path, value in sources.items()}, cases=results,
                  retrieval_starts=len(results), donor_boundary_supported=len(supported),
                  acquired_but_missed_xy_first_contact=phases, recovered_on_another_order=[r['case'] for r in supported
                                                                                          if any(r['order_success'].values())],
                  new_rollouts=0, plus_training_inputs=0)
    with (HERE / 'residual_handoff_readback.json').open('x') as handle:
        json.dump(report, handle, indent=2)
    print({k: v for k, v in report.items() if k not in ('sources', 'cases')}, flush=True)


if __name__ == '__main__':
    main()
