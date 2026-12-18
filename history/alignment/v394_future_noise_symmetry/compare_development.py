"""Compare independently verified same-case results and historical failures."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
HISTORY = BASE.parent / 'reports/native784_coverage_after_local_robust_20261122.json'
NAMES = ('antithetic_future_flow', 'independent_future_flow')
SLICES = {'Clean': 20, 'Plus': 120, 'Light Conditions': 40, 'Background Textures': 40, 'Sensor Noise': 40}


def compare(paths):
    cuts = [json.loads(p.read_bytes()) for p in paths]
    assert tuple(r['arm'] for r in cuts) == NAMES
    assert cuts[0]['protocol'] == cuts[1]['protocol']
    rows = [{case['case']: case for case in receipt['rows']} for receipt in cuts]
    assert all(len(group) == r['actual_completed'] for group, r in zip(rows, cuts, strict=True))
    common = sorted(rows[0].keys() & rows[1].keys())
    for key in common:
        a, b = (mapping[key] for mapping in rows)
        assert all(a[k] == b[k] for k in ('case', 'task', 'category', 'native_success'))
        assert a['actual_video_seed_count'] > 0 and b['actual_video_seed_count'] > 0

    old_failures = set(json.loads(HISTORY.read_text())['groups']['plus']['shared_failures_remaining'])
    assert len(old_failures) == 38
    results = {}
    for category, total in SLICES.items():
        cases = [key for key in common if rows[0][key]['category'] == category or
                 (category == 'Plus' and rows[0][key]['category'] != 'Clean')]
        assert len(cases) <= total
        scores = {}
        for name, group in zip(NAMES, rows, strict=True):
            gained = [key for key in cases if group[key]['success'] and not group[key]['native_success']]
            lost = [key for key in cases if not group[key]['success'] and group[key]['native_success']]
            wins = sum(group[key]['success'] for key in cases)
            scores[name] = dict(successes=wins, gains=gained, losses=lost,
                                historical_shared_failures_recovered=sorted(set(gained) & old_failures),
                                max_success_if_all_remaining_win=wins + total - len(cases))
        results[category] = dict(common_cases=len(cases), total=total,
                                 native_successes=sum(rows[0][key]['native_success'] for key in cases),
                                 candidates=scores, historical_shared_failures_in_common=len(set(cases) & old_failures),
                                 same_cases=cases)
    total_done = len(common) == 140 and all(x['final_summary_sha256'] for x in cuts)
    return dict(utc=datetime.now(timezone.utc).isoformat(),
                complete_fixed_development=bool(total_done),
                slices=results, observed={r['arm']: dict(cases=r['actual_completed'],
                      verified_seeds=r['actual_video_seeds_verified']) for r in cuts},
                sources={str(f): sha256(f.read_bytes()).hexdigest() for f in (*paths, HISTORY)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('receipts', type=Path, nargs=2)
    cli.add_argument('--require-complete', action='store_true')
    args = cli.parse_args()
    evidence = compare(args.receipts)
    if args.require_complete:
        assert evidence['complete_fixed_development']
    with args.output.open('x') as stream:
        json.dump(evidence, stream, indent=2)
        stream.write('\n')
    for key, stats in evidence['slices'].items():
        print(key, stats['common_cases'], stats['native_successes'],
              {name: val['successes'] for name, val in stats['candidates'].items()},
              {name: len(val['historical_shared_failures_recovered']) for name, val in stats['candidates'].items()})
