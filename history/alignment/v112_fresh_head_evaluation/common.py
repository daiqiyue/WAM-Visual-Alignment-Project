import json
from v33.common import ROOT,SHARED,sha,digest

BASE=ROOT/'alignment/v112_fresh_head_evaluation'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v112_fresh_head_evaluation'
TRAIN=ROOT/'alignment/v111_scratch_multilayer_head'
FAMILY='v112_fresh_multilayer_final20000'


def checked_plan():
    p=json.loads((BASE/'execution_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for name,expected in p['sources'].items():assert sha(ROOT/name)==expected,name
    protocol=json.loads((BASE/'evaluation_protocol.json').read_text())
    assert protocol['identity_sha256']==p['protocol_sha256']
    assert protocol['identity_sha256']==digest({k:v for k,v in protocol.items() if k!='identity_sha256'})
    for case in protocol['cases']:assert sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
    return p,protocol
