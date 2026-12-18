import json
import fcntl
from contextlib import contextmanager
from pathlib import Path
from v33.common import ROOT,SHARED,sha,digest

BASE=Path(__file__).parent
ASSETS=SHARED/'assets/cosmos_visual_alignment/v111_scratch_multilayer_head'


def plan():
    p=json.loads((BASE/'execution_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for name,expected in p['sources'].items():assert sha(ROOT/name)==expected,name
    return p


@contextmanager
def storage_snapshot_lock():
    # Cooperate with the existing v107 checkpoint writers. No policy/source edit.
    with (ROOT/'alignment/v107_action_key_main/storage.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)
