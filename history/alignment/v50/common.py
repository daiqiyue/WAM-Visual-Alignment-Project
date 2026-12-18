"""Clean-only DINOv3 patch supervision, matched warm-native Theia structure."""
import json
from v33.common import ROOT,SHARED,digest,now,sha,write
BASE=ROOT/'alignment/v50'

def plan():
    value=json.loads((BASE/'plan.json').read_text())
    assert value['identity_sha256']==digest({k:v for k,v in value.items() if k!='identity_sha256'})
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    return value
