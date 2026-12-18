from pathlib import Path
import json
from v33.common import ROOT,SHARED,allocation,digest,now,sha,write
BASE=ROOT/'alignment/v69_native_regression'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v69_native_regression'


def plan():
    p=json.loads((BASE/'evaluation_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    return p
