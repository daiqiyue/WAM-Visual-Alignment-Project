"""Cross-check completed scaled wrist shards against native 20k and aligned 10k."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
NATIVE = BASE / 'native_control_verified.json'
LOWER = BASE.parent / 'v129_motion_correspondence/development/summary.json'
FIELDS = ('case_id', 'task_index', 'category', 'suite', 'perturbation', 'init_state_id', 'policy_seed', 'protocol_sha256')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan_path = OUT / 'plan.json'
    plan, native, lower = (read(path) for path in (plan_path, NATIVE, LOWER))
    assert native['fixed_protocol'] == plan['protocol'] and native['model']['sha256'] == plan['matched_native']
    assert all(sha(Path(path)) == value for path, value in native['sources'].items())
    by_case = {
        'native20k': {r['case_id']: r for r in native['rows']},
        'aligned10k': {r['case_id']: r for r in lower['rows'] if r['arm'] == 'correspondence'},
    }
    assert all(set(controls) == set(plan['cases']) and len(controls) == 140 for controls in by_case.values())
    hashes = dict(native20k=plan['matched_native'], aligned20k=plan['point']['receipt']['sha256'])
    hashes['aligned10k'], = {r['checkpoint_sha256'] for r in by_case['aligned10k'].values()}
    sources = {str(p): sha(p) for p in (plan_path, NATIVE, LOWER, Path(__file__))}
    joined = []
    jobs = [native['job']]
    for i in range(7):
        path = OUT / f'verified_shard{i}.json'
        if not path.is_file():
            break
        packet = read(path)
        assert len(packet['rows']) == 20 and packet['eval_plan_sha256'] == plan['identity_sha256']
        for candidate in packet['rows']:
            case = candidate['case_id']
            assert case == plan['cases'][len(joined)] and candidate['arm'] == 'wrist_correspondence_20k'
            record = dict(aligned20k=candidate, **{name: rows[case] for name, rows in by_case.items()})
            starts = []
            scores = {}
            for name, trial in record.items():
                assert all(trial[k] == candidate[k] for k in FIELDS)
                assert trial['checkpoint_sha256'] == hashes[name]
                assert trial['protocol_sha256'] == plan['protocol']
                meta = Path(trial['metadata'])
                assert sha(meta) == trial['metadata_sha256']
                start = read(meta.with_name('canonical_start_guard.json'))
                assert start['passed']
                starts.append(start['actual'])
                scores[name] = trial['success']
            assert starts[0] == starts[1] == starts[2]
            joined.append(dict(**{k: candidate[k] for k in FIELDS}, score=scores))
        sources[str(path)] = sha(path)
        jobs.append(str(packet['job']))
    state = subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(jobs),'-o','JobID,State,ExitCode'],text=True)
    assert set(state.splitlines()) == {f'{job}|COMPLETED|0:0' for job in jobs}
    assert joined and sum(row['suite'] == 'clean' for row in joined) == 20
    results = {}
    for name in ('Clean','Plus','Light Conditions','Background Textures','Sensor Noise'):
        selected = [r for r in joined if r['category'] == name or (name == 'Plus' and r['suite'] == 'plus')]
        outcomes = {arm: sum(row['score'][arm] for row in selected) for arm in hashes}
        paired = {}
        for control in by_case:
            wins = [r['case_id'] for r in selected if r['score']['aligned20k'] > r['score'][control]]
            losses = [r['case_id'] for r in selected if r['score']['aligned20k'] < r['score'][control]]
            paired[control] = dict(wins=wins, losses=losses)
        results[name] = dict(n=len(selected), successes=outcomes, paired=paired)
    n = results['Plus']['n']
    output = OUT/f'verified_scaling_prefix_clean20_plus{n}.json'
    if not output.exists():
        with output.open('x') as stream:
            json.dump(dict(utc=datetime.now(timezone.utc).isoformat(), complete=n==120, checkpoints=hashes,
                           metrics=results, rows=joined, source_sha256=sources), stream, indent=2)
            stream.write('\n')
    print({k: (v['successes'], v['n']) for k,v in results.items()})


if __name__ == '__main__':
    main()
