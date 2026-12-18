"""Measure the paired clean-to-OOD gap and consistency across training orders."""

import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'order_replication_results'
ORDERS = ('0', '1', '2')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def interval(values):
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(46).integers(0, len(values), size=(20000, len(values)))
    return (100 * np.quantile(values[draws].mean(axis=1), [0.025, 0.975])).tolist()


def task_gap(clean, ood, n_tasks=10):
    values = []
    for task in range(n_tasks):
        clean_task = [r['router'] for r in clean if r['task'] == task]
        ood_task = [r['router'] for r in ood if r['task'] == task]
        assert clean_task and ood_task, task
        values.append(float(np.mean(clean_task) - np.mean(ood_task)))
    router_clean = float(np.mean([r['router'] for r in clean]))
    router_ood = float(np.mean([r['router'] for r in ood]))
    assert np.isclose(np.mean(values), router_clean - router_ood)
    clean_change = float(np.mean([r['router'] - r['native'] for r in clean]))
    ood_gain = float(np.mean([r['router'] - r['native'] for r in ood]))
    gap = router_clean - router_ood
    shortfall = max(0, int(np.ceil((router_clean - 0.1) * len(ood) - 1e-8)) - sum(r['router'] for r in ood))
    return dict(gap_points=100 * float(gap), interval_points=interval(values),
                clean_change_points=100 * float(clean_change), ood_gain_points=100 * float(ood_gain),
                extra_successes_for_10_point_gap=shortfall,
                thresholds=dict(clean_retained=clean_change >= -0.05 - 1e-8,
                                ood_improved=ood_gain >= 0.1 - 1e-8, gap_at_most_10=gap <= 0.1 + 1e-8))


def outcome_patterns(rows):
    patterns = Counter()
    by_category = defaultdict(Counter)
    case_rows = defaultdict(dict)
    for row in rows:
        assert row['order'] not in case_rows[row['case']]
        case_rows[row['case']][row['order']] = row
    details = []
    for case, records in sorted(case_rows.items()):
        assert set(records) == set(ORDERS)
        category, = {r['category'] for r in records.values()}
        n = [records[order]['native'] for order in ORDERS]
        r = [records[order]['router'] for order in ORDERS]
        pattern = tuple(b - a for a, b in zip(n, r, strict=True))
        if max(pattern) == min(pattern) == 1:
            label = 'improved_all_orders'
        elif max(pattern) == min(pattern) == -1:
            label = 'worse_all_orders'
        elif min(pattern) < 0 < max(pattern):
            label = 'mixed_gain_loss'
        elif max(pattern) == 1:
            label = 'improved_some_without_losses'
        elif min(pattern) == -1:
            label = 'worse_some_without_gains'
        else:
            label = 'equal_all_orders'
        patterns[label] += 1
        by_category[category][label] += 1
        if not any(r):
            patterns['router_failed_every_order'] += 1
            by_category[category]['router_failed_every_order'] += 1
            if not any(n):
                patterns['both_failed_every_order'] += 1
                by_category[category]['both_failed_every_order'] += 1
        details.append(dict(case=case, category=category, native=n, router=r, pattern=label))
    return dict(distinct_cases=len(case_rows), patterns=patterns, categories=by_category, cases=details)


def check_rows(rows, plan):
    expected = plan['cases']
    seen = set()
    assert len(rows) == len(expected) * len(ORDERS)
    for row in rows:
        key = row['order'], row['case']
        assert row['order'] in ORDERS and key not in seen
        seen.add(key)
        intended = expected[row['case']]['case']
        assert row['task'] == intended['task_index'] and row['category'] == intended['category']
        assert row['actor'] == plan['references'][row['case']]['router_actor']
        assert row['native'] in (0, 1) and row['router'] in (0, 1)


def main():
    report = RESULTS / 'verified.json'
    table = RESULTS / 'paired.csv'
    manifest = HERE / 'order_replication_lock.json'
    verified = read(report)
    assert verified['csv_sha256'] == digest(table) and verified['lock'] == digest(manifest)
    assert verified['new_rollouts'] == 640 and verified['plus_training_inputs'] == verified['optimizer_updates'] == 0
    with table.open(newline='') as source:
        rows = [{**row, **{key: int(row[key]) for key in ('task', 'native', 'router')}}
                for row in csv.DictReader(source)]
    check_rows(rows, read(manifest))
    groups = {}
    for order in (*ORDERS, 'pooled'):
        use = [r for r in rows if order == 'pooled' or r['order'] == order]
        clean = [r for r in use if r['category'] == 'Clean']
        ood = [r for r in use if r['category'] != 'Clean']
        for label, subset in (('OOD seven', ood), ('OOD six', [r for r in ood if r['category'] != 'Language Instructions'])):
            summary = verified['groups'][order][label]
            assert len(subset) == summary['n'] and all(sum(r[a] for r in subset) == summary[a] for a in ('native', 'router'))
            gap = task_gap(clean, subset)
            assert np.isclose(gap['gap_points'], summary['router_clean_minus_ood_points'])
            groups.setdefault(order, {})[label] = gap
    ood_patterns = outcome_patterns([r for r in rows if r['category'] != 'Clean'])
    record = dict(sources={str(p): digest(p) for p in (manifest, report, table)}, groups=groups, ood=ood_patterns,
                  new_optimizer_updates=0, new_rollouts=0,
                  scope='Order repeats share starts. Task bootstrap resamples all runs of a task together.')
    with (RESULTS / 'gap_readback.json').open('x') as handle:
        json.dump(record, handle, indent=2)
    print(groups, ood_patterns['patterns'])


if __name__ == '__main__':
    main()
