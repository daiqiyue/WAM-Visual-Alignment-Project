"""New diagnostic correction; all legacy model/result bytes remain read-only."""
from pathlib import Path
from v24.common import ROOT,read,sha,digest

HERE=Path(__file__).resolve().parent
LEGACY=ROOT/'alignment/v24/visited_state_intervention1'


def write_new(path,value):
    import json
    with Path(path).open('x') as f:json.dump(value,f,indent=2)


def gate():
    from v24.visited_state_intervention1.common import gate as legacy_gate
    old=legacy_gate();plan=read(HERE/'evidence/plan.json')
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    assert plan['legacy_plan_sha256']==old['identity_sha256']
    assert all(sha(p)==h for p,h in plan['sources'].items())
    assert read(HERE/'evidence/CPU_fixture_locked.json')['passed']
    return plan
