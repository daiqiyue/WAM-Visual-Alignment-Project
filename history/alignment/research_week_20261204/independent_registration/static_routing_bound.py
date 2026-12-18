"""Bound a single episode-start choice shared by all clean training orders."""

from datetime import datetime, timezone
import json

from .reserve import HERE
from .run import RUNS, checked_group, inputs


def evaluate():
    lock, identity = inputs()
    arms = lock['arms']
    orders = sorted(map(int, lock['checkpoints']))
    assert orders == [0, 1, 2] and lock['plus_training_inputs'] == 0
    observed = {}
    for order in orders:
        digest = lock['checkpoints'][str(order)]['digest']
        for cid, record in lock['records'].items():
            try:
                group = checked_group(RUNS / f'order_{order}', record['case'], identity, order, digest)
            except (FileNotFoundError, json.JSONDecodeError):
                group = {}
            observed[order, cid] = {arm: rec['success'] for arm, rec in group.items()}

    categories = {}
    cases = {}
    for cid, record in lock['records'].items():
        category = record['case']['category']
        known = [observed[order, cid] for order in orders]
        bounds = {arm: dict(floor=sum(results.get(arm, False) for results in known),
                            ceiling=sum(results.get(arm, True) for results in known)) for arm in arms}
        row = dict(category=category, task=record['case']['task_index'],
                   observed=known, observed_rollouts=sum(map(len, known)), bounds=bounds,
                   shared_choice_floor=max(r['floor'] for r in bounds.values()),
                   shared_choice_ceiling=max(r['ceiling'] for r in bounds.values()),
                   order_specific_choice_ceiling=sum(any(r.get(arm, True) for arm in arms) for r in known))
        assert row['shared_choice_floor'] <= row['shared_choice_ceiling'] <= row['order_specific_choice_ceiling']
        cases[cid] = row
        categories.setdefault(category, []).append(row)

    def reduce(rows):
        metrics = ['observed_rollouts', 'shared_choice_floor', 'shared_choice_ceiling', 'order_specific_choice_ceiling']
        return {metric: sum(r[metric] for r in rows) for metric in metrics} | dict(
            physical_cases=len(rows), policy_trials_per_arm=len(rows) * len(orders),
            complete_physical_cases=sum(row['observed_rollouts'] == len(arms) * len(orders) for row in rows),
            no_possible_successes_for_any_arm=sum(row['shared_choice_ceiling'] == 0 for row in rows))

    clean, ood = categories['Clean'], [row for row in cases.values() if row['category'] != 'Clean']
    assert len(clean) == 20 and len(ood) == 120
    native_clean_floor = sum(r['bounds']['native']['floor'] for r in clean)
    native_ood_floor = sum(r['bounds']['native']['floor'] for r in ood)
    min_clean = native_clean_floor - 3
    min_ood = max(6 * min_clean - 36, native_ood_floor + 36)
    totals = reduce(ood)
    timestamp = datetime.now(timezone.utc)
    output = dict(execution=identity, scope='Retrospective upper bound for selecting one recorded actor per case '
                  'at episode start, shared across all three training orders. Unmeasured outcomes count as successes '
                  'when bounding from above. This calculation uses evaluation outcomes for accounting only.',
                  utc=timestamp.isoformat(), clean=reduce(clean), ood=dict(totals,
                      minimum_required_at_native_clean_floor=min_ood,
                      minimum_new_successes_outside_existing_arm_choices=max(0, min_ood - totals['shared_choice_ceiling'])),
                  categories={key: reduce(rows) for key, rows in categories.items()},
                  verified_rollouts=sum(row['observed_rollouts'] for row in cases.values()),
                  cases=cases, new_policy_rollouts=0, new_training_inputs=0)
    path = HERE / f"static_routing_bound_{timestamp.strftime('%Y%m%dT%H%M%SZ')}.json"
    with path.open('x') as handle:
        json.dump(output, handle, indent=2)
        handle.write('\n')
    print(path, output['verified_rollouts'], output['ood'], flush=True)


if __name__ == '__main__':
    evaluate()
