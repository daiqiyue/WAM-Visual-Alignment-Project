"""Read-only model and case identity for a privileged-current-image diagnostic."""
from pathlib import Path
from v24.common import ROOT, read, sha, digest

HERE = Path(__file__).resolve().parent


def write_new(path, value):
    import json
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2)


def gate():
    from v24.replay_clean_qualification6.common import gate as replay_gate
    replay = replay_gate()
    proof = read(ROOT/'alignment/v24/replay_clean_qualification6/evidence/completed.json')
    assert proof['passed'] and proof['plan_sha256'] == replay['identity_sha256']
    plan = read(HERE/'evidence/plan.json')
    assert digest({k:v for k,v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert all(sha(p) == h for p,h in plan['sources'].items())
    for model in plan['models']:
        assert sha(model['checkpoint']) == model['sha256']
    return plan
