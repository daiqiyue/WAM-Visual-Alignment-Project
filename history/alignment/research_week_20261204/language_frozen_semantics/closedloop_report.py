"""Verify and summarize the fixed paired language rollouts."""

from argparse import ArgumentParser
import csv
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write


HERE = Path(__file__).resolve().parent


def report(pilot_job, main_job):
    plan = HERE / 'closedloop_execution.json'
    contract = read(plan)
    paths = [HERE / f'closedloop_GPU_{job}' / 'verified.json' for job in (pilot_job, main_job)]
    sources = {str(path): sha(path) for path in paths}
    rows = []
    for path, expected_trials in zip(paths, (3, 57), strict=True):
        proof = read(path)
        assert proof['plan'] == sha(plan) and proof['plus_training_inputs'] == 0
        assert proof['new_rollouts'] == expected_trials == 3 * len(proof['rows'])
        for cid, trials in proof['rows'].items():
            assert set(trials) == set(contract['arms']) and cid in contract['pairs']
            for arm, result in trials.items():
                base = path.parent / cid / arm
                receipt = base / 'verified.json'
                assert read(receipt) == result and result['reset_and_all_chunk_seeds_verified']
                assert all(sha(base / name) == digest for name, digest in result['assets'].items())
                sources[str(receipt)] = sha(receipt)
            clean, raw, resolved = (trials[arm] for arm in contract['arms'])
            assert clean['case_id'] == contract['pairs'][cid][0]['case_id']
            assert raw['case_id'] == resolved['case_id'] == cid
            assert raw['instruction']['observed'] == raw['instruction']['effective'] == resolved['instruction']['observed']
            if resolved['instruction']['effective'] == raw['instruction']['observed']:
                assert resolved['assets']['actions.npy'] == raw['assets']['actions.npy']
            elif resolved['instruction']['effective'] == clean['instruction']['observed']:
                assert resolved['assets']['actions.npy'] == clean['assets']['actions.npy']
            rows.append(dict(case=cid, clean_case=clean['case_id'], clean=int(clean['success']),
                             raw=int(raw['success']), resolved=int(resolved['success']),
                             resolver_accepted=resolved['instruction']['resolution']['prediction'] is not None,
                             canonical_text_exact=resolved['instruction']['effective'] == clean['instruction']['observed'],
                             online_resolution_seconds=resolved['instruction']['seconds']))
    assert len(rows) == len({row['case'] for row in rows}) == len(contract['pairs']) == 20
    totals = {arm: sum(r[arm] for r in rows) for arm in ('clean', 'raw', 'resolved')}
    gained, lost = (sorted(r['case'] for r in rows if r['resolved'] - r['raw'] == sign) for sign in (1, -1))
    out = HERE / 'closedloop_results'
    out.mkdir()
    with (out / 'paired.csv').open('x', newline='') as handle:
        table = csv.DictWriter(handle, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    write(out / 'verified.json', dict(plan=sha(plan), sources=sources, totals=totals, gained=gained, lost=lost,
                                     rows=rows, scored_rollouts=60, policy_optimizer_updates=0, plus_training_inputs=0,
                                     scope='Previously exposed official Long language development pairs only.'))
    print(totals, len(gained), len(lost), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('pilot_job', type=int)
    cli.add_argument('main_job', type=int)
    args = cli.parse_args()
    report(args.pilot_job, args.main_job)
