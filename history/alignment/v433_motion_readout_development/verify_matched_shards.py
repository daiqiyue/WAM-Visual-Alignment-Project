"""Check all independently verified shards available for both motion conditions."""

from hashlib import sha256
import json
from pathlib import Path

from . import trace_contrast as trace


def check_start(row):
    packet = trace.read(Path(row['metadata']).parent / 'canonical_start_guard.json')
    assert packet['passed']
    return packet['actual']


def read_shard(path, sources):
    data = path.read_bytes()
    sources[str(path)] = sha256(data).hexdigest()
    sealed = json.loads(data)
    rows = {r['case_id']: r for r in sealed['rows']}
    assert len(rows) == len(sealed['rows']) == 20 and all(r['suite'] == 'plus' for r in rows.values())
    return rows


def run():
    sources, rows, included = {}, [], []
    for shard in range(1, 7):
        candidates = {arm: trace.ROOT / 'development' / arm / f'verified_shard{shard}.json' for arm in trace.ARMS}
        if not all(p.is_file() for p in candidates.values()):
            continue
        included.append(shard)
        ref = read_shard(trace.REFERENCE / f'verified_shard{shard}.json', sources)
        arms = {name: read_shard(source, sources) for name, source in candidates.items()}
        assert all(group.keys() == ref.keys() for group in arms.values())
        for case, old in ref.items():
            pair = {name: {**group[case], 'task': group[case]['task_index']} for name, group in arms.items()}
            fields = ('checkpoint_sha256', 'protocol_sha256', 'task_index', 'category', 'policy_seed', 'init_state_id')
            assert all(all(row[k] == old[k] for k in fields) and check_start(row) == check_start(old) for row in pair.values())
            rows.append(trace.compare_case(case, pair, old))
    assert len(rows) == len({row['case'] for row in rows}) == 20 * len(included)
    assert 40 < len(rows) < 120, 'Use existing 40-case receipt or completed full audit'
    totals = trace.summarize(rows)
    paired = {
        arm: dict(gains=[r['case'] for r in rows if r['success'][arm] and not r['success']['v398']],
                  losses=[r['case'] for r in rows if r['success']['v398'] and not r['success'][arm]])
        for arm in trace.ARMS
    }
    categories = {k: trace.summarize([r for r in rows if r['category'] == k]) for k in sorted({r['category'] for r in rows})}
    destination = trace.ROOT / f'partial_verified_plus_{len(rows):03}.json'
    with destination.open('x') as stream:
        json.dump(dict(scope='All mutually audited completed Plus development shards; incomplete cohort',
                       shards=included, cases=len(rows), sources=sources, totals=totals, categories=categories,
                       paired_v398=paired, rows=rows), stream, indent=2)
        stream.write('\n')
    print('MATCHED_PLUS_SUBSET', included, totals['successful'],
          {arm: (len(counts['gains']), len(counts['losses'])) for arm, counts in paired.items()}, flush=True)


if __name__ == '__main__':
    run()
