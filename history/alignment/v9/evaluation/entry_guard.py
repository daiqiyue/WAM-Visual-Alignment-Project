"""Check selected control protocol/allocation before torch import."""
import hashlib
import json
from pathlib import Path
import sys
from v8.continue_budgeted import check_allocation


def main():
    base=Path(__file__).resolve().parent
    root=base.parents[2]
    path=base/'evidence/control2000_plan.json'
    assert path.exists(), 'No selected v9 evaluation protocol'
    plan=json.loads(path.read_text())
    value={k:v for k,v in plan.items() if k!='identity_sha256'}
    assert hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()==plan['identity_sha256']
    for name,expected in plan['sources'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
    check_allocation({'GPU_caps_seconds':{'training':plan['max_GPU_seconds']}},'full')
    assert 'torch' not in sys.modules
    print('v9 evaluation source/allocation gate passed before torch import',flush=True)


if __name__=='__main__':main()
