"""Count complete official trajectories without disclosing policy outcomes."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LOCK = HERE/'confirmation_policy_lock.json'
RUNS = HERE/'confirmation_runs'
JOBS = HERE/'confirmation_jobs.tsv'


def progress():
    raw = LOCK.read_bytes()
    lock = json.loads(raw)
    digest = sha256(raw).hexdigest()
    cases, arms = lock['records'], set(lock['conditions'])
    slots = {cid:i for i, slot in enumerate(lock['shards']) for cid in slot}
    assert len(cases)==len(slots)==160 and arms=={'native','router','candidate'}
    jobs = dict(line.split('\t') for line in JOBS.read_text().splitlines()) if JOBS.exists() else {}
    seen = set()
    failures = set()
    for run in sorted(RUNS.glob('GPU_*')):
        for home in run.iterdir():
            cid = home.name
            if cid not in cases or not home.is_dir():
                continue
            if (home/'infrastructure_error.json').is_file():
                failures.add(cid)
            for arm in arms:
                directory = home/'native' if arm=='native' else home/arm/'router'
                verified = directory/'verified.json'
                if not verified.is_file():
                    continue
                r = json.loads(verified.read_text())
                assert (r['execution'],r['case'],r['condition'],r['checkpoint']) == (
                    digest,cid,arm,lock['checkpoint']['digest'])
                assert (cid,arm) not in seen
                assert r['assets'] and all((directory/name).is_file() for name in r['assets'])
                seen.add((cid,arm))
    complete = {cid for cid in cases if all((cid,arm) in seen for arm in arms)}
    by_slot = Counter(slots[cid] for cid in complete)
    return dict(policy=lock['selection']['method'],submitted_shards=jobs,
                planned_trials=len(cases)*len(arms),written_receipts=len(seen),complete_cases=len(complete),
                complete_by_slot={i:by_slot[i] for i in range(len(lock['shards']))},
                cases_with_unresolved_infrastructure_record=len(failures-complete))


if __name__=='__main__':
    print(json.dumps(progress(),indent=2))
