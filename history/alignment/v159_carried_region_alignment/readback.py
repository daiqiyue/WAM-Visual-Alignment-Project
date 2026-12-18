"""Independently verify the completed paired Plus prefix before scoring it."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from reports.verify_live_pairs import PAIR_KEYS, completed, fingerprint, load, runtime_evidence
from v33.common import now


OUT = Path(__file__).resolve().parent / 'development'
ARMS = ('detached', 'aligned')


def readback():
    plan = load(OUT / 'plan.json')
    stats = defaultdict(Counter)
    files = [OUT / 'plan.json']
    excluded = set(plan['cases'][:20])
    case_ids = [case for case in plan['cases'] if case not in excluded]
    assert len(case_ids) == 120 and all(case.startswith('plus_') for case in case_ids)
    rows, jobs = [], []
    for shard in range(1, 7):
        paths = [OUT / arm / f'verified_shard{shard}.json' for arm in ARMS]
        if not all(path.is_file() for path in paths):
            break
        files.extend(paths)
        proofs = [load(path) for path in paths]
        expected = case_ids[(shard - 1) * 20:shard * 20]
        for arm, proof in zip(ARMS, proofs, strict=True):
            job = str(proof['job'])
            completed(job)
            jobs.append(job)
            assert proof['eval_plan_sha256'] == plan['identity_sha256']
            assert [r['case_id'] for r in proof['rows']] == expected
            checkpoint = plan['models'][arm]['receipt']['sha256']
            assert all(r['arm'] == arm and r['checkpoint_sha256'] == checkpoint for r in proof['rows'])
        for a, b in zip(*(proof['rows'] for proof in proofs), strict=True):
            assert all(a[k] == b[k] for k in PAIR_KEYS) and a['suite'] == 'plus'
            assert runtime_evidence(a)[0] == runtime_evidence(b)[0]
            x, y = bool(a['success']), bool(b['success'])
            direction = 'same' if x == y else 'gain' if y else 'loss'
            for label in ('Plus', a['category']):
                stats[label].update({'cases': 1, 'detached': int(x), 'aligned': int(y), direction: 1})
            rows.append(dict(**{k: a[k] for k in PAIR_KEYS}, detached=x, aligned=y, direction=direction,
                             detached_steps=a['steps'], aligned_steps=b['steps']))
    assert rows and len(rows) == len({r['case_id'] for r in rows})
    return dict(utc=now(), metrics=stats, jobs=jobs, rows=rows, changed=[r for r in rows if r['direction'] != 'same'],
                sources_sha256={str(f): fingerprint(f) for f in files}, scope='fixed exposed development Plus cases')


if __name__ == '__main__':
    import json

    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--save', action='store_true')
    args = cli.parse_args()
    result = readback()
    count = len(result['rows'])
    if args.save:
        with (OUT / f'plus_prefix{count}_paired_readback.json').open('x') as file:
            json.dump(result, file, indent=2)
            file.write('\n')
    print(json.dumps(result['metrics'], indent=2))
