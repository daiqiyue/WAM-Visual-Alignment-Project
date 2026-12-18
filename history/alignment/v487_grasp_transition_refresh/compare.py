"""Compare both completed first-closure refresh strategies on the paired roster."""

from pathlib import Path

from v33.common import sha, write

from . import evaluate


ROOT = Path(__file__).resolve().parent
ARMS = ('native', *evaluate.ARMS)
READ = evaluate.READ


def summarize(rows):
    result = dict(cases=len(rows), successes={name: sum(row[name] for row in rows.values()) for name in ARMS},
                  contrasts={})
    for candidate, reference in (('before_grasp', 'native'), ('after_grasp', 'native'), ('before_grasp', 'after_grasp')):
        result['contrasts'][f'{candidate}_vs_{reference}'] = {
            'gains': [key for key, row in rows.items() if row[candidate] and not row[reference]],
            'losses': [key for key, row in rows.items() if row[reference] and not row[candidate]],
        }
    return result


def main():
    locked, protocol = evaluate.checked()
    sources = {}
    rows = {case['case_id']: dict(category=case['category'], suite=case['suite']) for case in protocol['cases']}
    for arm in evaluate.ARMS:
        for suite in ('clean', 'plus'):
            source = ROOT / arm / f'verified_{suite}.json'
            receipt = READ(source)
            sources[str(source)] = sha(source)
            assert receipt['plan'] == locked['identity_sha256']
            assert all(sha(path) == value for path, value in receipt['sources'].items())
            assert {r['case'] for r in receipt['rows']} == {k for k, r in rows.items() if r['suite'] == suite}
            for record in receipt['rows']:
                case = rows[record['case']]
                assert record['category'] == case['category']
                assert case.get('native', record['native']) == record['native']
                case.update(native=record['native'], **{arm: record['success'], f'{arm}_extra': record['actual_extra_observation']})
    counts = {category: summarize({key: row for key, row in rows.items() if
              row['category'] == category or category == 'Plus' and row['suite'] == 'plus'}) for category in
              ('Clean', 'Plus', 'Background Textures', 'Light Conditions', 'Sensor Noise')}
    assert [counts[name]['cases'] for name in counts] == [20, 120, 40, 40, 40]
    hard_cases = READ(evaluate.HARD)['synopsis']['Background Textures']['failed_all']
    sources[str(evaluate.HARD)] = sha(evaluate.HARD)
    assert len(set(hard_cases)) == len(hard_cases) == 23
    hard = {key: rows[key] for key in hard_cases}
    assert all(row['category'] == 'Background Textures' and not row['native'] for row in hard.values())
    counts['23 archived common background failures'] = summarize(hard)
    trigger_totals = {group: {name: sum(row[f'{name}_extra'] for row in rows.values() if
                      row['suite'] == group) for name in evaluate.ARMS} for group in ('clean', 'plus')}
    output = ROOT / 'paired_final.json'
    assert not output.exists()
    write(output, dict(plan=locked['identity_sha256'], sources=sources, counts=counts, extra_observations=trigger_totals,
                       rows=rows, new_policy_updates=0, formal_holdout_opened=False))
    for group, result in counts.items():
        print(group, result['successes'], result['contrasts'])


if __name__ == '__main__':
    main()
