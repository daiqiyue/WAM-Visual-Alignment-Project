"""Read every trajectory and report task-paired uncertainty without dropping failures."""

from argparse import ArgumentParser
from collections import Counter
import csv

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import write

from .reserve import ARMS, CATEGORIES, HERE
from .run import RUNS, checked_group, inputs


TITLES = dict(native='Native v184', retrieval='Fixed DINOv2 retrieval',
              router='Original router', registered='Router with registration')


def task_interval(values):
    assert len(values) == 10
    rng = np.random.default_rng(78)
    values = np.array(values, dtype=float)
    draws = values[rng.integers(0, 10, (20000, 10))].mean(axis=1)
    return np.quantile(draws * 100, [.025, .975]).tolist()


def groups(rows):
    return {name: [row for row in rows if row['category'] == name or (name == 'OOD' and row['category'] != 'Clean')]
            for name in (*CATEGORIES, 'OOD')}


def outcome(rows, arm):
    return sum(row[arm] for row in rows)


def rate(rows, arm):
    return outcome(rows, arm) / len(rows)


def compare(rows, reference):
    cells = [[row['registered'] - row[reference] for row in rows if row['task'] == task] for task in range(10)]
    assert len({len(cell) for cell in cells}) == 1
    diff = Counter(delta for cell in cells for delta in cell)
    delta = (diff[1] - diff[-1]) * 100 / len(rows)
    return dict(gained=diff[1], lost=diff[-1], delta_points=delta,
                task_interval_points=task_interval([np.mean(cell) for cell in cells]))


def gap(grouped, arm):
    clean, ood = grouped['Clean'], grouped['OOD']
    paired = [rate([row for row in clean if row['task'] == task], arm) -
              rate([row for row in ood if row['task'] == task], arm) for task in range(10)]
    estimate = (rate(clean, arm) - rate(ood, arm)) * 100
    assert np.isclose(estimate, np.mean(paired) * 100)
    return dict(points=estimate, task_interval_points=task_interval(paired))


def tabulate(rows):
    grouped = groups(rows)
    assert len(grouped['OOD']) * 7 == len(rows) * 6
    score = {name: dict(cases=len(items), successes={arm: outcome(items, arm) for arm in ARMS},
                       registration_applied=sum(row['applied'] for row in items),
                       matched={ref: compare(items, ref) for ref in ARMS[:-1]})
             for name, items in grouped.items()}
    clean_gap = {arm: gap(grouped, arm) for arm in ARMS}
    gates = dict(
        native_ood_gain_ge_10=score['OOD']['matched']['native']['delta_points'] >= 10 - 1e-8,
        registered_clean_to_ood_gap_le_10=clean_gap['registered']['points'] <= 10 + 1e-8,
        native_clean_loss_le_5=score['Clean']['matched']['native']['delta_points'] >= -5 - 1e-8,
    )
    return dict(scores=score, gaps=clean_gap, point_gates=gates)


def recorded(orders):
    lock, identity = inputs()
    rows = []
    for order in orders:
        checkpoint = lock['checkpoints'][str(order)]['digest']
        for cid, meta in lock['records'].items():
            case = meta['case']
            group = checked_group(RUNS / f'order_{order}', case, identity, order, checkpoint)
            assert set(group) == set(ARMS), (order, cid, sorted(group))
            router, registered = group['router'], group['registered']
            shifted = group['native']['first']['camera_settings'] != meta['witness']['camera_settings']
            assert not shifted
            rows.append(dict(order=order, case=cid, task=case['task_index'], category=case['category'],
                             init=case['init_state_id'], official_id=case.get('official_id'), route=router['choice'],
                             previously_recorded_variant=case.get('official_name_in_recorded_sources'),
                             applied=registered['registration']['applied'],
                             registration_reason=registered['registration']['reason'],
                             observation=router['first'],
                             receipts={arm: group[arm]['receipt'] for arm in ARMS},
                             reasons={arm: group[arm]['reason'] for arm in ARMS},
                             **{arm: int(group[arm]['success']) for arm in ARMS}))
    assert len(rows) == len(orders) * 140
    return identity, rows


def report(orders):
    identity, rows = recorded(orders)
    separately = {str(order): tabulate([row for row in rows if row['order'] == order]) for order in orders}
    pooled = tabulate(rows)
    outcomes = {}
    for row in rows:
        outcomes.setdefault(row['case'], []).append(row['observation'])
    exact_images = sum(all(first == witness for witness in others) for first, *others in outcomes.values())
    unrecorded = [row for row in rows if row['previously_recorded_variant'] is False]
    record_only = sorted({row['case'] for row in rows if row['previously_recorded_variant'] is True})
    sensitivity = dict(trials_per_arm=len(unrecorded), successes={arm: outcome(unrecorded, arm) for arm in ARMS},
                       known_variant_case_ids=record_only)
    scope = 'Official Long subset across six perturbation categories, with cases repeated across orders.'
    suffix = 'all_orders' if len(orders) == 3 else '_'.join(map(str, orders))
    target = HERE / ('results_' + suffix)
    target.mkdir(exist_ok=True)
    document = dict(lock=identity, scope=scope, conditions=list(ARMS), independent_case_count=len(outcomes),
                    scored_rollouts=len(rows) * len(ARMS), exact_start_across_orders=exact_images,
                    plus_training_inputs=0, per_order=separately, pooled=pooled, variant_name_sensitivity=sensitivity,
                    rows=rows)
    write(target / 'verified.json', document)
    with (target / 'paired_cases.csv').open('w', newline='') as handle:
        fields = ['order', 'case', 'task', 'category', 'init', 'official_id', 'previously_recorded_variant',
                  'route', 'applied', 'registration_reason',
                  *ARMS, *(arm + '_receipt' for arm in ARMS), *(arm + '_termination' for arm in ARMS)]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields if key in row} |
                            {arm + '_receipt': row['receipts'][arm] for arm in ARMS} |
                            {arm + '_termination': row['reasons'][arm] for arm in ARMS})
    heading = ['# New official Long case comparison', '', scope, '',
               '| Condition | ' + ' | '.join(TITLES[arm] for arm in ARMS) + ' |',
               '|---|' + '---:|' * len(ARMS)]
    for name, result in pooled['scores'].items():
        fields = [f"{result['successes'][arm]}/{result['cases']}" for arm in ARMS]
        heading.append(f'| {name} | ' + ' | '.join(fields) + ' |')
    overall = pooled['scores']['OOD']['matched']
    for arm, result in overall.items():
        lo, hi = result['task_interval_points']
        heading.extend(('', f"Compared with {TITLES[arm]}, registration gained {result['gained']} and lost "
                        f"{result['lost']} paired OOD successes. The net difference was {result['delta_points']:+.1f} points "
                        f"with a descriptive task-paired interval from {lo:+.1f} to {hi:+.1f}."))
    for order, result in separately.items():
        ood = result['scores']['OOD']['successes']
        clean = result['scores']['Clean']['successes']
        heading.extend(('', f"Order {order} scored registered clean {clean['registered']}/20 and OOD {ood['registered']}/120. "
                        f"The clean-to-OOD gap was {result['gaps']['registered']['points']:.1f} points."))
    if len(orders) > 1:
        heading.extend(('', f'Exact reproduced start signatures across training orders occurred on {exact_images}/140 cases. '
                        'Reported policy conditions remain paired within each case and order.'))
    heading.extend(('', f'{len(record_only)} physical cases had a recorded variant name. All used new official '
                    'initializations relative to the audit. On unrecorded variant names, the raw counts were ' +
                    ', '.join(f"{TITLES[arm]} {sensitivity['successes'][arm]}/{len(unrecorded)}" for arm in ARMS) + '.'))
    (target / 'findings.md').write_text('\n'.join(heading) + '\n')
    print('Verified', document['scored_rollouts'], 'trajectories', pooled['scores']['OOD'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('order', nargs='+', type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    assert args.order == sorted(set(args.order))
    report(args.order)
