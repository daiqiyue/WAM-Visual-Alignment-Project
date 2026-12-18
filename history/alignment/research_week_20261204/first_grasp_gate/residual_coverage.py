"""Audit which development failures the three measured paths still leave open."""

from collections import defaultdict
from fractions import Fraction
from math import ceil
from pathlib import Path

from ..camera_geometry_gate.qualify import read, sha, write


HERE = Path(__file__).resolve().parent


def counts(rows):
    solved = {arm:sum(r[arm] for r in rows) for arm in ('native','router','guarded')}
    return dict(cases=len(rows),successes=solved,
                any_path=sum(any(r[arm] for arm in solved) for r in rows),
                no_path=sum(not any(r[arm] for arm in solved) for r in rows),
                native_only=sum(r['native'] and not (r['router'] or r['guarded']) for r in rows),
                new_only=sum(r['guarded'] and not (r['native'] or r['router']) for r in rows))


def main():
    final, shadow = HERE/'direct_verified.json', HERE/'opportunity_bounds.json'
    score, coverage = read(final), read(shadow)
    assert score['lock'] == sha(HERE/'direct_lock.json') and score['new_rollouts'] == 23
    assert score['plus_training_inputs'] == coverage['plus_training_inputs'] == 0
    archive = {r['case']:r for r in coverage['rows']}
    assert len(archive) == len(score['rows']) == 320
    by_category = defaultdict(list)
    for row in score['rows']:
        old = archive[row['case']]
        assert old['category'] == row['category'] and old['original'] == row['original']
        by_category[row['category']].append(dict(case=row['case'],native=old['native'],router=row['original'],
                                                 guarded=row['guarded'],switch=old['switch']))
    clean = counts(by_category['Clean'])
    ood = [r for k,items in by_category.items() if k!='Clean' for r in items]
    result = counts(ood)
    clean_rate = Fraction(clean['successes']['guarded'],clean['cases'])
    target = ceil((clean_rate-Fraction(1,10))*len(ood))
    write(HERE/'residual_coverage.json',dict(sources={str(p):sha(p) for p in (final,shadow)},
        per_category={g:counts(items) for g,items in by_category.items()},
        all_ood=result,clean=clean,near_clean_target_count=target,
        needed_candidate_gains=target-result['successes']['guarded'],
        minimum_new_behaviors_for_oracle=target-result['any_path'],
        scope='Hindsight union across measured policy paths on the same exposed development cases.',
        unidentified_failures=[r['case'] for r in ood if not (r['native'] or r['router'] or r['guarded'])],
        plus_training_inputs=0,new_rollouts=0))


if __name__ == '__main__':
    main()
