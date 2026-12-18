"""Reuse native evaluation environment exports; isolate outputs and preserve attempt1."""
from pathlib import Path
import json
import sys
from v33.common import ROOT,SHARED,digest,sha

BASE=Path(__file__).resolve().parent


def identity():
    value=json.loads((BASE/'environment_smoke_plan_v2.json').read_text())
    assert value['identity_sha256']==digest({k:v for k,v in value.items() if k!='identity_sha256'})
    for name,expected in value['sources'].items():assert sha(ROOT/name)==expected,name
    return value


def main():
    identity()
    sys.path.insert(0,str(BASE))
    import environment_smoke as original
    original.BASE=BASE/'attempt2'
    original.BASE.mkdir(exist_ok=True)
    original.ASSETS=SHARED/'assets/cosmos_visual_alignment/evaluation_scope_20261115/seven_category_smoke_v2'
    original.plan=identity
    # The parent must send fresh children through this same scoped entry.
    original.__file__=__file__
    original.main()


if __name__=='__main__':main()
