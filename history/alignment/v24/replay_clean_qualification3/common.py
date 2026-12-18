"""Fixed one-case simulation-only qualification; original results are read-only."""
from pathlib import Path
import json
from v24.common import ROOT,read,sha,digest

HERE=Path(__file__).resolve().parent


def write_new(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2)


def gate():
    from v24.evaluation.common import source_gate
    training,_,_=source_gate()
    plan=read(HERE/'evidence/plan.json')
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    assert plan['training_plan_sha256']==training['identity_sha256']
    assert all(sha(p)==h for p,h in plan['sources'].items())
    assert read(HERE/'evidence/CPU_contact_fixture.json')['passed']
    assert read(HERE/'evidence/CPU_sensor_fixture.json')['passed']
    return plan
