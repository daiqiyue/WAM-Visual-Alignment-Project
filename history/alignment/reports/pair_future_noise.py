"""Independently join accepted native vs future-noise evaluation shards."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


OUT = Path(__file__).resolve().parents[1] / 'v135_video_noise_factorization/development'
PAIR_FIELDS = ('case_id', 'task_index', 'category', 'suite', 'perturbation', 'init_state_id', 'policy_seed')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main(write):
    plan = read(OUT / 'plan.json')
    assert plan['clean_selection'] == 'future_only'
    sources = {str(OUT / 'plan.json'): sha(OUT / 'plan.json')}
    rows, jobs = [], []
    for shard in range(7):
        path = OUT / f'verified_shard{shard}.json'
        if not path.exists():
            break
        saved = read(path)
        assert saved['eval_plan_sha256'] == plan['identity_sha256'] and len(saved['rows']) == 40
        jobs.append(str(saved['job']))
        sources[str(path)] = sha(path)
        for native, candidate in zip(saved['rows'][::2], saved['rows'][1::2], strict=True):
            assert (native['arm'], candidate['arm']) == ('none', 'future_only')
            assert all(native[k] == candidate[k] for k in PAIR_FIELDS)
            assert native['case_id'] == plan['cases'][len(rows)]
            paths = [Path(row['metadata']) for row in (native, candidate)]
            assert [sha(path) for path in paths] == [row['metadata_sha256'] for row in (native, candidate)]
            guards = [read(path.with_name('canonical_start_guard.json')) for path in paths]
            assert all(g['passed'] for g in guards) and guards[0]['actual'] == guards[1]['actual']
            rows.append(dict(**{k: native[k] for k in PAIR_FIELDS}, native=native['success'], future_only=candidate['success'],
                             native_video=native['video'], future_video=candidate['video']))
    assert rows
    states = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', ','.join(jobs),
                                     '-o', 'JobID,State,ExitCode'], text=True).splitlines()
    assert set(states) == {f'{job}|COMPLETED|0:0' for job in jobs}
    metrics = {}
    for group in ('Clean', 'Plus', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
        subset = [r for r in rows if r['category'] == group or (group == 'Plus' and r['suite'] == 'plus')]
        metrics[group] = dict(cases=len(subset), native=sum(r['native'] for r in subset), future_only=sum(r['future_only'] for r in subset),
                              wins=[r['case_id'] for r in subset if r['future_only'] > r['native']],
                              losses=[r['case_id'] for r in subset if r['future_only'] < r['native']])
    count = metrics['Plus']['cases']
    filename = OUT / f'verified_prefix_clean20_plus{count}_20261120.json'
    if write:
        with filename.open('x') as stream:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(), scope='contiguous fixed exposed paired development cases',
                           completed_scope=count == 120, metrics=metrics, rows=rows, source_sha256=sources), stream, indent=2)
            stream.write('\n')
    print(filename, {name: (m['future_only'], m['native'], m['cases'], len(m['wins']), len(m['losses'])) for name, m in metrics.items()})


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--write', action='store_true')
    main(args.parse_args().write)
