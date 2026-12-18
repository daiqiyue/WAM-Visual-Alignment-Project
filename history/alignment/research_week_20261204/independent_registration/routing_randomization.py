"""Check if the observed appearance routing beats a budget-matched blind assignment."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / 'clean_appearance_router'
ACTORS = ('native', 'retrieval')
ORDERS = (0, 1, 2)


def sha(data):
    return sha256(data).hexdigest()


def matched_pairs(rows):
    cells = defaultdict(dict)
    case_cells = {}
    for row in rows:
        key = row['task'], row['category']
        cid, order, route = row['case'], row['order'], row['route']
        assert case_cells.setdefault(cid, key) == key
        assert order in ORDERS and (order, cid) not in cells[key]
        assert route in ACTORS and all(row[actor] in (0, 1) for actor in ACTORS)
        assert row['router'] == row[route]
        cells[key][order, cid] = row
    categories = {category for _, category in cells}
    assert len(categories) == 7 and 'Clean' in categories
    assert set(cells) == {(task, category) for task in range(10) for category in categories}
    pairs = []
    for (task, category), values in sorted(cells.items()):
        left, right = sorted(cid for order, cid in values if order == 0)
        assert set(values) == {(order, cid) for order in ORDERS for cid in (left, right)}
        arms = [(values[order, left], values[order, right]) for order in ORDERS]
        observed = sum(a['router'] + b['router'] for a, b in arms)
        swapped = sum(a[b['route']] + b[a['route']] for a, b in arms)
        pairs.append(dict(task=task, category=category, cases=(left, right), observed=observed, swapped=swapped))
    return pairs


def conditional_reference(pairs):
    counts = Counter({0: 1})
    for row in pairs:
        next_counts = Counter()
        for score, multiplicity in counts.items():
            next_counts[score + row['observed']] += multiplicity
            next_counts[score + row['swapped']] += multiplicity
        counts = next_counts
    observed = sum(row['observed'] for row in pairs)
    permutations = 2 ** len(pairs)
    assert sum(counts.values()) == permutations and counts[observed] > 0

    def quantile(percent_per_thousand):
        cumulative = 0
        for score, multiplicity in sorted(counts.items()):
            cumulative += multiplicity
            if cumulative * 1000 >= percent_per_thousand * permutations:
                return score
        raise AssertionError('No conditional quantile')

    return dict(scored_trials=len(pairs) * 2 * len(ORDERS), observed_router_successes=observed,
                expected_blind_successes=sum(x * n for x, n in counts.items()) / permutations,
                central_95_percent=[quantile(25), quantile(975)],
                fraction_at_least_observed=sum(n for x, n in counts.items() if x >= observed) / permutations,
                potential_score_changes=sum(row['observed'] != row['swapped'] for row in pairs),
                stratum_count=len(pairs), per_score_assignment_counts=dict(sorted(counts.items())))


def historical_rows():
    verified = LEGACY / 'replicated_actor_headroom.json'
    receipt = json.loads(verified.read_bytes())
    assert receipt['verified_receipts'] == 1260 and receipt['new_policy_rollouts'] == 0
    root = LEGACY / 'expanded_results/paired_cases.csv'
    paths = [root] + [LEGACY / f'replica_evaluation/order_{order}/expanded_results/paired_cases.csv' for order in (1, 2)]
    rows = []
    inputs = {str(verified): sha(verified.read_bytes())}
    for order, path in zip(ORDERS, paths, strict=True):
        raw = path.read_bytes()
        assert sha(raw) == receipt['source_tables'][str(path)]
        inputs[str(path)] = sha(raw)
        for row in csv.DictReader(raw.decode().splitlines()):
            rows.append(dict(order=order, case=row['case'], task=int(row['task']), category=row['category'],
                             route=row['choice'], router=int(row['success']),
                             native=int(row['native']), retrieval=int(row['retrieval'])))
    return rows, inputs


def independent_rows():
    execution = HERE / 'execution.json'
    verified = HERE / 'results_all_orders/verified.json'
    raw, source = verified.read_bytes(), execution.read_bytes()
    report, lock = json.loads(raw), json.loads(source)
    assert report['lock'] == sha(source) and report['plus_training_inputs'] == 0
    assert report['scored_rollouts'] == lock['score_budget'] == 1680
    keys = {(row['order'], row['case']) for row in report['rows']}
    assert len(keys) == len(report['rows']) == 420
    assert keys == {(order, cid) for order in ORDERS for cid in lock['records']}
    for row in report['rows']:
        case = lock['records'][row['case']]['case']
        assert (row['task'], row['category']) == (case['task_index'], case['category'])
    return report['rows'], {str(verified): sha(raw), str(execution): sha(source)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=('historical', 'independent'))
    panel = parser.parse_args().panel
    rows, inputs = (historical_rows if panel == 'historical' else independent_rows)()
    pairs = matched_pairs(rows)
    subsets = {key: [cell for cell in pairs if cell['category'] == key] for key in sorted({x['category'] for x in pairs})}
    subsets['OOD'] = [cell for cell in pairs if cell['category'] != 'Clean']
    result = {name: conditional_reference(subset) for name, subset in subsets.items()}
    document = dict(panel=panel, sources=inputs, scores=result, task_category_pairs=pairs, new_policy_rollouts=0,
                    scope='Descriptive conditional blind assignment. Each within-task/category swap is shared across all three training orders. The diagnostic conditions on the realized assignments and never selects or trains any policy.')
    with (HERE / f'routing_randomization_{panel}.json').open('x') as handle:
        json.dump(document, handle, indent=2)
        handle.write('\n')
    print(json.dumps({key: {name: value for name, value in row.items() if name != 'per_score_assignment_counts'}
                      for key, row in result.items()}, indent=2))


if __name__ == '__main__':
    main()
