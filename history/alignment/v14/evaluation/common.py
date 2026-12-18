"""Immutable exposed-development protocol and fixed endpoint provenance."""
import json
from pathlib import Path
from v14.prepare_training import ROOT,BASE,PLAN,sha,digest,MODES

HERE=Path(__file__).resolve().parent


def protocol():
    value=json.loads((HERE/'protocol.json').read_text())
    assert digest({k:v for k,v in value.items() if k!='identity_sha256'})==value['identity_sha256']
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    return value


def selected_plan():
    parent=protocol();value=json.loads((HERE/'selected_plan.json').read_text())
    assert digest({k:v for k,v in value.items() if k!='identity_sha256'})==value['identity_sha256']
    assert value['protocol_sha256']==parent['identity_sha256'] and value['cases']==parent['cases'] and value['sources']==parent['sources']
    assert [m['mode'] for m in value['models']]==list(MODES) and all(m['step']==2000 for m in value['models'])
    for model in value['models']:assert sha(model['checkpoint'])==model['sha256']
    return value
