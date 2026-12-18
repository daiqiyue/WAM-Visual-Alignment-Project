"""Isolated DINOv3 dense-patch diagnostic; no policy training interface."""
import json
from v33.common import ROOT,SHARED,digest,now,sha,write
BASE=ROOT/'alignment/v49'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v49_dinov3_patch_sensitivity'

def plan():
    value=json.loads((BASE/'plan.json').read_text())
    assert value['identity_sha256']==digest({k:v for k,v in value.items() if k!='identity_sha256'})
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    return value
