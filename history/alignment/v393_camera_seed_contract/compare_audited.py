"""Compare the seed-audited candidate receipts on their common cases."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


CASE_COUNTS = {'Clean': 20, 'Light Conditions': 40, 'Background Textures': 40, 'Sensor Noise': 40, 'Plus': 120}


def compare(sources):
    arms, source_hashes, audit_counts = {}, {}, {}
    protocols = set()
    for path in sources:
        contents = path.read_bytes()
        report = json.loads(contents)
        label = report['candidate']
        assert label not in arms
        source_hashes[str(path)] = sha256(contents).hexdigest()
        audit_counts[label] = dict(
            completed=report['actual_completed'],
            each_chunk_seed_checked=report['actual_video_seeds_verified'],
            final_summary_sha256=report['final_summary_sha256'],
        )
        protocols.add(report['protocol'])
        arms[label] = {r['case']: r for r in report['rows']}
        assert len(arms[label]) == report['actual_completed']
        assert all(r['actual_video_seed_count'] > 0 for r in arms[label].values())
    assert len(protocols) == 1 and len(arms) == 3
    common = sorted(set.intersection(*(set(r) for r in arms.values())))
    reference = next(iter(arms.values()))
    for case in common:
        assert all(all(rows[case][field] == reference[case][field]
                       for field in ('task', 'category', 'native_success')) for rows in arms.values())

    scores = {}
    for category, full_count in CASE_COUNTS.items():
        cases = [k for k in common if reference[k]['category'] == category or
                 (category == 'Plus' and reference[k]['category'] != 'Clean')]
        remaining = full_count - len(cases)
        assert remaining >= 0
        metrics = {}
        for label, outcome in arms.items():
            gained = [k for k in cases if outcome[k]['success'] and not reference[k]['native_success']]
            lost = [k for k in cases if not outcome[k]['success'] and reference[k]['native_success']]
            success = sum(outcome[k]['success'] for k in cases)
            metrics[label] = dict(successes=success, gains=gained, losses=lost,
                                  full_score_upper_bound=success + remaining)
        scores[category] = dict(cases=len(cases), planned_cases=full_count,
                                native_successes=sum(reference[k]['native_success'] for k in cases),
                                candidates=metrics, case_ids=cases)
    complete = len(common) == 140 and all(x['final_summary_sha256'] for x in audit_counts.values())
    return dict(utc=datetime.now(timezone.utc).isoformat(), protocol=protocols.pop(),
                full_development_complete=bool(complete), audited=audit_counts, common_cases=scores,
                scope='Fixed exposed development cases. For unfinished runs this is only the completed intersection.',
                sources=source_hashes)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('sources', type=Path, nargs=3)
    cli.add_argument('--require-complete', action='store_true')
    args = cli.parse_args()
    result = compare(args.sources)
    if args.require_complete:
        assert result['full_development_complete'], 'All 140 cases must be independently verified for each candidate'
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    for label, values in result['common_cases'].items():
        print(label, values['cases'], values['native_successes'],
              {name: row['successes'] for name, row in values['candidates'].items()})
