"""Three independent clean-only ARPS controls; innovation weighting is disabled."""
import json
from pathlib import Path
from v33.common import ROOT,SHARED,allocation,digest,now,sha,write
BASE=ROOT/'alignment/v67_arps'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v67_arps'
ARMS=('none','current','future')

def plan():
    p=json.loads((BASE/'experiment_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    return p

def sources(p):
    for name,expected in p['sources'].items():assert sha(ROOT/name)==expected,name

def location(arm,target,qualification=False):
    assert arm in ARMS
    return BASE/'outputs'/f'{arm}_{"qual" if qualification else "main"}{target}_attempt0'
