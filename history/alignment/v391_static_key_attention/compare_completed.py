"""Compare finished camera interventions on matched trials and the historical failures."""

from argparse import ArgumentParser
from pathlib import Path

from v33.common import now, sha, write
from v381_matched_reader_bands.compare import paired
from .readback import readback


BASE = Path(__file__).resolve().parents[1]
HISTORY = BASE / 'reports/native784_coverage_after_local_robust_20261122.json'
ANCHOR = BASE / 'v184_query_free_wrist_policy/development'
FILTERS = tuple(BASE / folder / 'complete_activation_20261122.json' for folder in
                ('v386_clean_sensor_calibration', 'v387_multiscale_luminance',
                 'v388_clean_edge_restoration', 'v389_clean_color_cast'))
read = readback.read


def run(output, directional_file, static_file):
    refs = [ANCHOR / f'verified_shard{i}.json' for i in range(7)]
    native = {row['case_id']: bool(row['success']) for path in refs for row in read(path)['rows']}
    meta = {row['case_id']: dict(task=row['task_index'], category=row['category'])
            for path in refs for row in read(path)['rows']}
    hard = set(read(HISTORY)['groups']['plus']['shared_failures_remaining'])
    assert len(hard) == 38 and all(not native[k] and meta[k]['category'] != 'Clean' for k in hard)
    assert len(native) == 140
    candidates, sources = {}, [HISTORY, *refs, *FILTERS, directional_file]
    for f in FILTERS:
        d = read(f)
        assert d['complete']
        candidates[d['candidate']] = {row['case']: bool(row['success']) for row in d['rows']}
        assert all(bool(r['reference_success']) == native[r['case']] for r in d['rows'])
    for name, file in (('directional_attention', directional_file), ('static_external_keys', static_file)):
        if file is None:
            continue
        d = read(file)
        assert d['actual_completed'] == 140 and d['final_summary_sha256']
        assert all(r['native_success'] == native[r['case']] for r in d['rows'])
        candidates[name] = {row['case']: row['success'] for row in d['rows']}
        sources.append(file)
    assert all(x.keys() == native.keys() for x in candidates.values())
    hard_recovered = {name: sorted(k for k in hard if results[k]) for name, results in candidates.items()}
    sampled_only = {k: [name for name, results in candidates.items() if results[k]]
                    for k, orig in native.items() if not orig and meta[k]['category'] != 'Clean'}
    result = dict(utc=now(), scope='fixed exposed development; no benchmark-wide result',
                  native_successes={group: sum(native[k] for k, item in meta.items() if item['category'] == group)
                                    for group in sorted({x['category'] for x in meta.values()})},
                  candidates={k: paired(native, values, meta) for k, values in candidates.items()},
                  historically_failed=sorted(hard), recovered_by_candidate=hard_recovered,
                  recoveries_among_native_failures={k: v for k, v in sampled_only.items() if v},
                  sources={str(p): sha(p) for p in sources})
    assert not output.exists()
    write(output, result)
    print({name: (scores['Plus']['candidate_success'], len(hard_recovered[name]))
           for name, scores in result['candidates'].items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('directional', type=Path)
    cli.add_argument('static', nargs='?', type=Path)
    args = cli.parse_args()
    run(args.output, args.directional, args.static)
