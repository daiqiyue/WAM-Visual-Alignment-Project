import json
from v33.common import ROOT,SHARED,sha,digest,write,now,allocation
BASE=ROOT/'alignment/v80_native7500_evaluation'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v80_native7500_evaluation'
ARMS=('none','current','future')

def binding(filename):
    p=json.loads((BASE/filename).read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    return p

def load_plan():
    p=binding('evaluation_plan.json')
    for c in p['cases']:assert sha(c['canonical_start_reference'])==c['canonical_reference_sha256'],c['case_id']
    return p
