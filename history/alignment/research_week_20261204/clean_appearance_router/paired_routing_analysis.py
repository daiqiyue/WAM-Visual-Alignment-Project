"""Separate actor coverage from case-specific routing on completed paired panels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from math import comb
from pathlib import Path
import csv
import hashlib
import json


def fixed_count_distribution(deltas, count):
    """Count all ways choosing exactly count cases for retrieval can change successes."""
    signs = Counter(deltas)
    weights = Counter()
    for loses, wins in product(range(signs[-1] + 1), range(signs[1] + 1)):
        ties = count - loses - wins
        if 0 <= ties <= signs[0]:
            weights[wins - loses] += comb(signs[-1], loses) * comb(signs[0], ties) * comb(signs[1], wins)
    assert sum(weights.values()) == comb(len(deltas), count)
    return weights


def conditional_route(rows, strata):
    """Exact blind-routing reference with the observed retrieval budget in each stratum."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in strata)].append(row)
    distribution = Counter({sum(row['native'] for row in rows): 1})
    informative_groups = 0
    for group in groups.values():
        deltas = [row['retrieval'] - row['native'] for row in group]
        count = sum(row['choice'] == 'retrieval' for row in group)
        stratum = fixed_count_distribution(deltas, count)
        informative_groups += len(stratum) > 1
        combined = Counter()
        for baseline, weight in distribution.items():
            for delta, multiplicity in stratum.items():
                combined[baseline + delta] += weight * multiplicity
        distribution = combined
    total = sum(distribution.values())
    expected = sum(score * weight for score, weight in distribution.items()) / total
    observed = sum(row['success'] for row in rows)
    accumulated = 0
    central = []
    for score, weight in sorted(distribution.items()):
        accumulated += weight
        if not central and accumulated * 40 >= total:
            central.append(score)
        if accumulated * 40 >= 39 * total:
            central.append(score)
            break
    return dict(strata=list(strata), groups=len(groups), informative_groups=informative_groups,
                observed=observed, expected=expected, central_95_counts=central,
                delta_points=100 * (observed - expected) / len(rows),
                fraction_blind_assignments_at_or_above_observed=sum(weight for score, weight in distribution.items()
                                                                  if score >= observed) / total)


def actor_coverage(rows):
    counts = Counter((row['native'], row['retrieval']) for row in rows)
    route_misses = [row['case'] for row in rows if not row['success'] and (row['native'] or row['retrieval'])]
    failures = len(rows) - sum(row['success'] for row in rows)
    assert failures == counts[0, 0] + len(route_misses)
    return dict(n=len(rows), native_only=counts[1, 0], retrieval_only=counts[0, 1], both_succeed=counts[1, 1],
                both_fail=counts[0, 0], success=sum(row['success'] for row in rows),
                either_actor_succeeds=len(rows) - counts[0, 0], route_misses=route_misses)


def analyze(rows):
    groups = defaultdict(list)
    for row in rows:
        assert row['choice'] in ('native', 'retrieval') and row['success'] == row[row['choice']]
        assert all(row[arm] in (0, 1) for arm in ('native', 'retrieval', 'success'))
        groups[row['category']].append(row)
        if row['category'] != 'Clean':
            groups['OOD'].append(row)
    return dict(coverage={key: actor_coverage(group) for key, group in groups.items()},
                conditional={key: dict(category=conditional_route(groups[key], ('category',)),
                                       category_and_task=conditional_route(groups[key], ('category', 'task')))
                             for key in ('Clean', 'OOD')})


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_complete(panel_dir):
    analysis = panel_dir / 'analysis.json'
    table = panel_dir / 'paired_cases.csv'
    manifest = json.loads(analysis.read_text())
    assert file_digest(table) == manifest['case_table']
    with table.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = manifest['groups']['Clean']['n'] + manifest['groups']['OOD']['n']
    assert len(rows) == expected == len({row['case'] for row in rows})
    for row in rows:
        row.update({name: int(row[name]) for name in ('task', 'native', 'retrieval', 'success')})
    for category, group_stats in manifest['groups'].items():
        group = [row for row in rows if row['category'] == category or (category == 'OOD' and row['category'] != 'Clean')]
        assert len(group) == group_stats['n']
        for arm in ('native', 'retrieval', 'success'):
            key = 'router' if arm == 'success' and 'router' in group_stats else arm
            assert sum(row[arm] for row in group) == group_stats[key]
    return rows, dict(case_table=manifest['case_table'], completed_report=file_digest(analysis))


def main(panel_dir, output):
    rows, source = read_complete(panel_dir)
    result = dict(source=source, **analyze(rows),
                  scope='Retrospective analysis of completed pairs, with zero new rollouts or policy tuning. '
                        'The either-actor count uses paired outcomes. Blind routing fixes the observed number '
                        'of retrieval selections in each stratum and allocates them uniformly. These conditional '
                        'tail fractions describe the finite panel and do not measure seed or task generalization.')
    with output.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.panel, args.output)
