"""Report a category only after every planned paired start in that category is verified."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import json

from .report import compare
from .run import HERE, RUNS, checked_group, inputs


def gap_bounds(observed, arms, clean_total, ood_total):
    bounds = {}
    for arm in arms:
        clean_ok = observed['Clean', arm, True]
        clean_fail = observed['Clean', arm, False]
        ood_ok = observed['OOD', arm, True]
        ood_fail = observed['OOD', arm, False]
        assert clean_ok + clean_fail <= clean_total and ood_ok + ood_fail <= ood_total
        smallest_gap = (clean_ok / clean_total - (ood_total - ood_fail) / ood_total) * 100
        largest_gap = ((clean_total - clean_fail) / clean_total - ood_ok / ood_total) * 100
        bounds[arm] = dict(clean_successes_known=clean_ok, clean_failures_known=clean_fail,
                           ood_successes_known=ood_ok, ood_failures_known=ood_fail,
                           largest_possible_ood_successes=ood_total - ood_fail,
                           smallest_possible_clean_minus_ood_points=smallest_gap,
                           largest_possible_clean_minus_ood_points=largest_gap,
                           clean_ood_gap_le_10_still_possible=smallest_gap <= 10 + 1e-8)
    return bounds


def readback(order):
    lock, identity = inputs()
    digest = lock['checkpoints'][str(order)]['digest']
    summaries = {}
    observed = Counter()
    verified_count = 0
    for category in lock['categories']:
        cases = [row['case'] for row in lock['records'].values() if row['case']['category'] == category]
        assert len(cases) == 20
        rows = []
        for case in cases:
            try:
                arms = checked_group(RUNS / f'order_{order}', case, identity, order, digest)
            except (json.JSONDecodeError, FileNotFoundError):
                continue
            verified_count += len(arms)
            split = 'Clean' if category == 'Clean' else 'OOD'
            observed.update((split, arm, record['success']) for arm, record in arms.items())
            if set(arms) != set(lock['arms']):
                continue
            row = {arm: int(record['success']) for arm, record in arms.items()}
            rows.append(dict(row, case=case['case_id'], task=case['task_index'],
                             applied=arms['registered']['registration']['applied']))
        summary = dict(planned_cases=20, completed_cases=len(rows))
        if len(rows) == 20:
            assert sorted(row['task'] for row in rows) == sorted(list(range(10)) * 2)
            summary.update(successes={arm: sum(row[arm] for row in rows) for arm in lock['arms']},
                           registered_vs_router=compare(rows, 'router'),
                           registered_vs_native=compare(rows, 'native'),
                           registration_applied=sum(row['applied'] for row in rows), cases=rows)
        summaries[category] = summary
    stamp = datetime.now(timezone.utc)
    bounds = gap_bounds(observed, lock['arms'], 20, 20 * (len(lock['categories']) - 1))
    report = dict(utc=stamp.isoformat(), execution=identity, order=order, verified_rollouts=verified_count,
                  planned_rollouts=len(lock['records']) * len(lock['arms']), categories=summaries,
                  all_case_bounds=bounds,
                  scope='Complete predeclared categories and deterministic bounds over all assignments to unfinished outcomes. No incomplete-subset estimate of the pooled OOD score.')
    target = HERE / f"category_progress_order{order}_{stamp.strftime('%Y%m%dT%H%M%SZ')}.json"
    with target.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(target, flush=True)
    print({key: {name: value for name, value in row.items() if name != 'cases'}
           for key, row in summaries.items()}, flush=True)
    print('All-case bounds', bounds, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('order', type=int, choices=(0, 1, 2))
    readback(parser.parse_args().order)
