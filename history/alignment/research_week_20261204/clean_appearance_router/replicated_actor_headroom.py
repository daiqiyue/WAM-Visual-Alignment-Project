"""Measure descriptive headroom of the existing two actors on archived scores."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPORT = HERE / 'replicated_official_panel.json'
OUTPUT = HERE / 'replicated_actor_headroom.json'
ACTORS = ('native', 'retrieval')
START = ('post_warmup_simulator_state_sha256', 'image_sha256', 'wrist_sha256',
         'proprio_sha256', 'instruction')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    report = read(REPORT)
    paths = [HERE / 'expanded_results/paired_cases.csv', *[
        HERE / f'replica_evaluation/order_{order}/expanded_results/paired_cases.csv' for order in (1, 2)]]
    orders, starts, sources = [], {}, {str(REPORT): digest(REPORT)}
    for order, path in enumerate(paths):
        reference = report['sources'][str(order)]
        sources[str(path)] = digest(path)
        assert sources[str(path)] == reference['case_table']
        table = {}
        with path.open(newline='') as handle:
            for row in csv.DictReader(handle):
                case = row['case']
                assert case not in table
                receipts = [read(Path(row[f'{arm}_receipt'])) for arm in (*ACTORS, 'router')]
                assert all(record['execution'] == reference['execution'] and record['case'] == case
                           and record['arm'] == arm for arm, record in zip((*ACTORS, 'router'), receipts, strict=True))
                first = tuple(receipts[0]['first'][key] for key in START)
                assert first == starts.setdefault(case, first)
                assert all(tuple(record['first'][key] for key in START) == first for record in receipts)
                scores = {arm: int(row[column]) for arm, column in zip((*ACTORS, 'router'), (*ACTORS, 'success'))}
                assert all(scores[arm] == record['success']
                           for arm, record in zip((*ACTORS, 'router'), receipts, strict=True))
                assert row['choice'] in ACTORS and scores['router'] == scores[row['choice']]
                table[case] = dict(category=row['category'], task=int(row['task']), **scores)
        assert len(table) == 140 and (not orders or table.keys() == orders[0].keys())
        orders.append(table)

    clean = [case for case, row in orders[0].items() if row['category'] == 'Clean']
    ood = [case for case in orders[0] if case not in clean]
    assert len(clean) == 20 and len(ood) == 120
    gates = []
    for order, table in enumerate(orders):
        clean_wins = sum(table[case]['router'] for case in clean)
        ood_wins = sum(table[case]['router'] for case in ood)
        still_needed = max(0, clean_wins * 6 - 12 - ood_wins)
        recoverable = [case for case in ood
                       if not table[case]['router'] and any(table[case][arm] for arm in ACTORS)]
        gates.append(dict(order=order, clean_wins=clean_wins, ood_wins=ood_wins, additional_needed=still_needed,
                          outcome_informed_ceiling=ood_wins + len(recoverable),
                          recoverable_by_switch=sorted(recoverable),
                          recoverable_by_category=dict(Counter(table[case]['category'] for case in recoverable))))

    shared = []
    for case in ood:
        per_actor = {arm: [table[case][arm] for table in orders] for arm in ACTORS}
        choice = max(ACTORS, key=lambda arm: sum(per_actor[arm]))
        shared.append(dict(case=case, category=orders[0][case]['category'], per_actor=per_actor,
                           outcome_informed_shared_choice=choice, successes=sum(per_actor[choice])))
    result = dict(scope='Historical diagnostic ceilings requiring outcome access; no policy selection or training',
                  source_tables=sources, paired_cases=140, verified_receipts=1260, orders=gates,
                  same_outcome_informed_actor_per_case_total=sum(row['successes'] for row in shared),
                  both_actors_fail_all_orders=[row['case'] for row in shared if not row['successes']],
                  cases=shared, new_policy_rollouts=0)
    with OUTPUT.open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print([(g['order'], g['additional_needed'], g['outcome_informed_ceiling'], g['recoverable_by_category'])
           for g in gates])
    print(result['same_outcome_informed_actor_per_case_total'], result['both_actors_fail_all_orders'])


if __name__ == '__main__':
    main()
