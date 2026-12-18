"""Independent execution plan; never edits the live training plan."""
import json
from pathlib import Path
from v33.common import ROOT,SHARED,sha,digest

BASE=ROOT/'alignment/v94_parallel_predictive_evaluation'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation'


def checked_plan():
    p=json.loads((BASE/'execution_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    protocol=json.loads((ROOT/p['protocol']).read_text())
    assert protocol['identity_sha256']==p['protocol_sha256']
    for case in protocol['cases']:
        assert sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
    return p,protocol
